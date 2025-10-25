# HW3

## 3-1

### 병렬화 방식

6중 for문 구조를 채택했습니다. 
  - 바깥 3중 for문은 행렬을 블록 단위로 쪼갭니다. 
  - 안쪽 3중 for문은 블록 안을 계산합니다. 

간단하게 맨 바깥 `ii` 부분에만 `openmp` 병렬화를 적용했습니다. (`dynamic`)

```c
void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
  omp_set_num_threads(num_threads);

  #pragma omp parallel for schedule(dynamic)
  for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
        
        int M_end = min(ii + BLOCK_SIZE, M);
        int N_end = min(jj + BLOCK_SIZE, N);
        int K_end = min(kk + BLOCK_SIZE, K);

        for (int i = ii; i < M_end; ++i) {
          for (int k = kk; k < K_end; ++k) {
            float a_val = A[i * K + k];
            for (int j = jj; j < N_end; ++j) {
              C[i * N + j] += a_val * B[k * N + j];
            }
          }
        }
      }
    }
  }
}
```

`run_performance.sh` 실행 결과는 다음과 같습니다. 

```
Avg. time: 0.736607 sec
Avg. throughput: 186.583706 GFLOPS
```
### OpenMP의 구조

OpenMP는 **컴파일러**와 **런타임 라이브러리**의 협업을 통해 스레드를 관리합니다. 사용자는 스레드를 직접 생성하지 않습니다.

#### 컴파일러 (컴파일 시점)

1.  `#pragma omp parallel` 지시어를 발견합니다.
2.  병렬로 실행될 코드 블록을 별개의 **'아웃라인 함수(outline function)'**로 분리합니다.
3.  원래 코드 위치에는 OpenMP **런타임 라이브러리를 호출**하는 코드를 삽입합니다. (예: "이 함수를 스레드 팀으로 실행시켜!")

#### 런타임 시스템 (실행 시점)

1.  프로그램 시작 시, 런타임은 **'스레드 풀(Thread Pool)'**을 미리 생성해 둡니다. (이때 내부적으로 `pthread_create` 같은 OS 함수를 사용합니다.)
2.  마스터 스레드가 컴파일러가 삽입한 '런타임 호출'을 실행하면, 런타임은 스레드 풀에서 잠자던 워커 스레드들을 **"깨웁니다."** (Fork)
3.  이 워커 스레드들에게 컴파일러가 만든 '아웃라인 함수'의 작업을 분배하여 실행시킵니다.
4.  모든 워커 스레드의 작업이 끝나면, 스레드들은 다시 풀로 돌아가 대기 상태가 됩니다. (Join)
5.  마스터 스레드만 다음 순차 코드를 계속 실행합니다.

이 **'Fork-Join' 모델**과 **스레드 풀 재사용** 방식 덕분에, 스레드를 매번 생성하고 파괴하는 비싼 비용 없이 효율적인 병렬 처리가 가능합니다.

### 스레드 갯수

사진은 32개의 코어를 이용해 스레드 갯수를 늘려가며 4096x4096 행렬을 행렬곱한 모습입니다. 

| ![GFLOPS](img_GFLOPS.png) | ![Time](img_TIME.png) |
|---:|---:|

스레드 갯수가 32개를 넘자 성능향상이 멈추었습니다. 성능 향상이 32개 스레드에서 멈춘 이유는 사용 중인 CPU가 가진 병렬 처리 능력의 물리적 한계가 32개이기 때문입니다. 스레드가 32개보다 많아지면 한 개의 코어에서 두 개 이상의 쓰레드를 처리하는 과정에서 오버헤드가 늘어나고, 성능향상이 둔화되거나 멈추게 됩니다. 

### scheduling 방식

OpenMP의 `schedule` 정책은 `parallel for` 루프의 반복 작업을 스레드에 분배하는 세 가지 방식을 제공합니다.

`schedule(static)`은 가장 단순한 방식으로, 컴파일 시점에 전체 작업을 스레드 개수만큼 **미리 균등하게** 나누어 할당합니다. 작업 요청에 따른 오버헤드가 거의 없어 루프 반복의 계산량이 모두 비슷할 때 가장 효율적입니다. 하지만 작업량이 불균등하면, 일이 일찍 끝난 스레드가 놀게 되어 로드 밸런싱이 나빠집니다.

`schedule(dynamic)`은 **실시간 요청** 기반으로 동작합니다. 스레드는 작은 작업 덩어리(chunk)를 하나씩 가져가 처리하고, 끝나는 즉시 다음 덩어리를 요청합니다. 이는 각 작업의 계산량이 들쭉날쭉할 때도 노는 스레드 없이 뛰어난 로드 밸런싱을 보장합니다. 단점은 스레드가 계속 작업을 요청해야 하므로 동기화 오버헤드가 가장 높습니다.

`schedule(guided)`는 `static`과 `dynamic`의 장점을 결합한 **하이브리드** 방식입니다. 처음에는 `static`처럼 매우 큰 덩어리를 할당하여 오버헤드를 줄입니다. 남은 작업이 줄어들수록 덩어리 크기를 `dynamic`처럼 점차 작게 줄여, 막판에 발생할 수 있는 로드 불균형을 해소합니다. 이는 작업량이 불균등하지만 `dynamic`의 높은 오버헤드가 부담될 때 적합한 절충안입니다.

실험 환경: Problem size: M = 4096, N = 4096, K = 4096; Number of threads: 32; Number of iterations: 10; Validation: on.

| Scheduling | Avg. time (sec) | Avg. throughput (GFLOPS) |
|---|---:|---:|
| Dynamic | 0.712015 | 193.028164 |
| Static  | 0.678717 | 202.498093 |
| Guided  | 0.706320 | 194.584575 |

위에서 구현된 행렬곱 코드는 각 작업의 계산량이 비슷하기 때문에 static 방식이 가장 좋은 성능을 보였습니다. 


## 3-2

### 실험방법

위의 코드의 구현을 보면, 전체 행렬을 작은 Mini Block으로 분리한 다음, 각 Mini Block 안에서 계산을 진행하는 것을 볼 수 있습니다. 따라서 이 프로그램에서는 크게 두 가지 용도로 메모리 공간이 쓰임을 알 수 있습니다. 
  - **블록 계산**이 진행되는 표면 메모리 공간  
  - **배열이 저장**되는 바깥 메모리 공간

### L1 Cache

### L2 Cache

배열의 전체 크기를 4096*4096으로 고정한 후, 블록의 사이즈를 계속 늘렸습니다. 한 블록 안에서

### L3 Cache

### 컴퓨터의 사양

`srun -p class1 -N 1 lscpu` 실행 결과는 다음과 같았습니다. 

```
srun: job 1722533 queued and waiting for resources
srun: job 1722533 has been allocated resources
Architecture:                    x86_64
CPU op-mode(s):                  32-bit, 64-bit
Byte Order:                      Little Endian
Address sizes:                   46 bits physical, 48 bits virtual
CPU(s):                          64
On-line CPU(s) list:             0-63
Thread(s) per core:              2
Core(s) per socket:              16
Socket(s):                       2
NUMA node(s):                    2
Vendor ID:                       GenuineIntel
CPU family:                      6
Model:                           85
Model name:                      Intel(R) Xeon(R) Silver 4216 CPU @ 2.10GHz
Stepping:                        7
CPU MHz:                         842.342
CPU max MHz:                     3200.0000
CPU min MHz:                     800.0000
BogoMIPS:                        4200.00
Virtualization:                  VT-x
L1d cache:                       1 MiB
L1i cache:                       1 MiB
L2 cache:                        32 MiB
L3 cache:                        44 MiB
NUMA node0 CPU(s):               0-15,32-47
NUMA node1 CPU(s):               16-31,48-63
Vulnerability Itlb multihit:     KVM: Mitigation: Split huge pages
Vulnerability L1tf:              Not affected
Vulnerability Mds:               Not affected
Vulnerability Meltdown:          Not affected
Vulnerability Spec store bypass: Mitigation; Speculative Store Bypass disabled via prctl and seccomp
Vulnerability Spectre v1:        Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:        Mitigation; Enhanced IBRS, IBPB conditional, RSB filling
Vulnerability Srbds:             Not affected
Vulnerability Tsx async abort:   Mitigation; TSX disabled
Flags:                           fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb cat_l3 cdp_l3 invpcid_single intel_ppin ssbd mba ibrs ibpb stibp ibrs_enhanced tpr_shadow vnmi flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid cqm mpx rdt_a avx512f avx512dq rdseed adx smap clflushopt clwb intel_pt avx512cd avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local dtherm ida arat pln pts pku ospke avx512_vnni md_clear flush_l1d arch_capabilities
```

이 시스템은 2개의 CPU 소켓으로 구성되어 있으며, 각 소켓에는 16개의 물리 코어가 있습니다. 따라서 총 32개의 물리 코어가 존재합니다. (각 코어는 2-way 하이퍼스레딩을 지원하여 총 64개의 논리 CPU로 보입니다.)

가장 빠르고 작은 **L1 캐시**는 각 **물리 코어** 전용입니다. L1d(데이터) 캐시 총합은 `1 MiB`이므로, 32개 코어가 각각 **32 KiB**씩 가집니다. 마찬가지로 L1i(명령어) 캐시 총합도 `1 MiB`이므로, 코어당 **32 KiB**를 가집니다.

다음 단계인 **L2 캐시** 역시 각 **물리 코어** 전용입니다. 총합은 `32 MiB`이며, 32개 코어가 나누어 가지므로 코어당 **1 MiB**의 L2 캐시가 할당됩니다.

마지막 단계인 **L3 캐시**는 코어 전용이 아니라, **하나의 소켓(CPU)에 속한 16개의 코어가 모두 공유**하는 방식입니다. L3 캐시 총합은 `44 MiB`이며, 시스템에 2개의 소켓이 있으므로 각 소켓(CPU)당 **22 MiB**의 L3 캐시를 공유합니다.