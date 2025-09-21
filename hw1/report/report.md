# 과제 1

## 1. Compilation Process

### 1.1 Preprocessing

- 아래 코드로 컴파일이 가능하다. 
    - `gcc sqrt.c -o sqrt -lm`
    - `-lm` : "수학 라이브러리를 연결하라"
- 다음과 같이 실행한다.
    - `./sqrt 2`
    - `1.41421356`
- Gemini와의 대화 : `-lm`의 의미는 무엇인가?
    - 라이브러리 = 공구함 🧰
        - 기본 공구함 (`libc`)
            - like `printf()`
            - 어떤 프로그램을 만들든 `gcc`가 항상 가져옴
        - 수학 전문 공구함 (`libm`)
            - like `sqrt()`
            - 모든 작업에 필요하지는 않음
            - `-lm`이라는 명령으로 요청
    - `-lm`이 없다면
        ```
        shpc059@login2:~/hw1/sqrt$ gcc sqrt.c -o sqrt
        /usr/bin/ld: /tmp/cc5PMVAq.o: in function `print_sqrt':
        sqrt.c:(.text+0x45): undefined reference to `sqrt'
        collect2: error: ld returned 1 exit status
        ```

#### (a)

- `cpp -v /dev/null -o /dev/null 2>&1`
    ```bash
    ignoring nonexistent directory "/usr/lib/gcc/x86_64-linux-gnu/9/../../../../x86_64-linux-gnu/include"
    #include "..." search starts here:
    #include <...> search starts here:
    /usr/lib/gcc/x86_64-linux-gnu/9/include
    /usr/local/include
    /usr/include/x86_64-linux-gnu
    /usr/include
    End of search list.
    COMPILER_PATH=/usr/lib/gcc/x86_64-linux-gnu/9/:/usr/lib/gcc/x86_64-linux-gnu/9/:/usr/lib/gcc/x86_64-linux-gnu/:/usr/lib/gcc/x86_64-linux-gnu/9/:/usr/lib/gcc/x86_64-linux-gnu/
    LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/9/:/usr/lib/gcc/x86_64-linux-gnu/9/../../../x86_64-linux-gnu/:/usr/lib/gcc/x86_64-linux-gnu/9/../../../../lib/:/lib/x86_64-linux-gnu/:/lib/../lib/:/usr/lib/x86_64-linux-gnu/:/usr/lib/../lib/:/usr/lib/gcc/x86_64-linux-gnu/9/../../../:/lib/:/usr/lib/
    COLLECT_GCC_OPTIONS='-E' '-v' '-o' '/dev/null' '-mtune=generic' '-march=x86-64'
    ```
- Gemini와의 대화 : `stdio.h`와 `math.h`는 어디에 있는가?
    1. `find /usr/include -name stdio.h`
        ```bash
        /usr/include/stdio.h
        /usr/include/c++/9/tr1/stdio.h
        /usr/include/x86_64-linux-gnu/bits/stdio.h
        ```
    2. `wc -l /usr/include/stdio.h`
        ```bash
        875 /usr/include/stdio.h
        ```
    3. `find /usr/include -name math.h`
        ```bash
        /usr/include/c++/9/tr1/math.h
        /usr/include/c++/9/math.h
        /usr/include/ucs/sys/math.h
        /usr/include/math.h
        ```
    4. `wc -l /usr/include/math.h`
        ```bash
        1341 /usr/include/math.h
        ```
    5. `less /usr/include/stdio.h`
        ```c
        extern int printf (const char *__restrict __format, ...);
        ```
        - printf 함수의 실제 코드는 C 표준 라이브러리(libc) 파일 안에 들어있다. 

#### (b)

- `gcc -E sqrt.c -o sqrt.i`
    - `-E` : 전처리까지만 진행하는 옵션

```c
extern int scanf (const char *__restrict __format, ...) ;
extern int printf (const char *__restrict __format, ...);
extern double sqrt (double __x) __attribute__ ((__nothrow__ , __leaf__)); extern double __sqrt (double __x) __attribute__ ((__nothrow__ , __leaf__));
```

#### (c)

**답 : 포함되어 있지 않다.**

- **전처리** → 컴파일 → 어셈블 → 링크
- 함수의 실제 구현 코드는 마지막 링크 단계에서 합쳐진다.
- 전처리 단계는 단순히 헤더 파일의 선언만 복사하는 것
    - **실제 구현**은 이미 컴파일된 라이브러리 형태로 존재
    - **링커**에 의해 최종 실행 파일에 합쳐진다. 

### 1.2 Compilation

#### (a)

- `gcc -c sqrt.c -o sqrt.o`
    - **전처리 → 컴파일 → 어셈블** → 링크

#### (b)

- `sqrt.o`의 포맷은 ELF(Executable and Linkable Format)이다. 
    - 컴퓨터가 이해할 수 있는 binary 정보
    - 링킹에 필요한 메타데이터

- `file sqrt.o`
    ```bash
    sqrt.o: ELF 64-bit LSB relocatable, x86-64, version 1 (SYSV), not stripped
    ```

- `objdump -d sqrt.o`
    ```bash
    sqrt.o:     file format elf64-x86-64

    Disassembly of section .text:

    0000000000000000 <fallback_print_usage>:
    0:   f3 0f 1e fa             endbr64 
    4:   55                      push   %rbp
    5:   48 89 e5                mov    %rsp,%rbp
    8:   48 8d 3d 00 00 00 00    lea    0x0(%rip),%rdi        # f <fallback_print_usage+0xf>
    f:   e8 00 00 00 00          callq  14 <fallback_print_usage+0x14>
    14:   48 8d 3d 00 00 00 00    lea    0x0(%rip),%rdi        # 1b <fallback_print_usage+0x1b>
    1b:   e8 00 00 00 00          callq  20 <fallback_print_usage+0x20>
    20:   bf 00 00 00 00          mov    $0x0,%edi
    25:   e8 00 00 00 00          callq  2a <print_sqrt>

    000000000000002a <print_sqrt>:
    2a:   f3 0f 1e fa             endbr64 
    2e:   55                      push   %rbp
    2f:   48 89 e5                mov    %rsp,%rbp
    32:   48 83 ec 10             sub    $0x10,%rsp
    36:   f2 0f 11 45 f8          movsd  %xmm0,-0x8(%rbp)
    3b:   48 8b 45 f8             mov    -0x8(%rbp),%rax
    3f:   66 48 0f 6e c0          movq   %rax,%xmm0
    44:   e8 00 00 00 00          callq  49 <print_sqrt+0x1f>
    49:   48 8d 3d 00 00 00 00    lea    0x0(%rip),%rdi        # 50 <print_sqrt+0x26>
    50:   b8 01 00 00 00          mov    $0x1,%eax
    55:   e8 00 00 00 00          callq  5a <print_sqrt+0x30>
    5a:   90                      nop
    5b:   c9                      leaveq 
    5c:   c3                      retq   

    000000000000005d <main>:
    5d:   f3 0f 1e fa             endbr64 
    61:   55                      push   %rbp
    62:   48 89 e5                mov    %rsp,%rbp
    65:   48 83 ec 10             sub    $0x10,%rsp
    69:   89 7d fc                mov    %edi,-0x4(%rbp)
    6c:   48 89 75 f0             mov    %rsi,-0x10(%rbp)
    70:   83 7d fc 02             cmpl   $0x2,-0x4(%rbp)
    74:   74 0a                   je     80 <main+0x23>
    76:   b8 00 00 00 00          mov    $0x0,%eax
    7b:   e8 00 00 00 00          callq  80 <main+0x23>
    80:   48 8b 45 f0             mov    -0x10(%rbp),%rax
    84:   48 83 c0 08             add    $0x8,%rax
    88:   48 8b 00                mov    (%rax),%rax
    8b:   48 89 c7                mov    %rax,%rdi
    8e:   e8 00 00 00 00          callq  93 <main+0x36>
    93:   e8 00 00 00 00          callq  98 <main+0x3b>
    98:   b8 00 00 00 00          mov    $0x0,%eax
    9d:   c9                      leaveq 
    9e:   c3                      retq   
    ```

### 1.3 Linking

#### (a)

- 에러 발생 이유 : `-lm` 옵션이 없기 때문
    - `printf`, `exit` 같은 인기 함수들은 `libc`에 있음
        - `gcc`는 기본적으로 자동 연결해줌
    - `sqrt`는  `limb` 라이브러리로 분리되어 있음

- 해결책 : `gcc sqrt.o -o sqrt -lm`
    - `-lm`: 수학 라이브러리도 링크

#### (b)

![](image.png)

## 2. C Programming

### 2.1 Shift

```c
// Function to print the 32-bit binary representation of a number
void printBits(unsigned int n) {
    for (int i = 31; i >= 0; i--) {
        printf("%d", (n >> i) & 1); 
    }
    printf("\n");
}
int main() {
    int a = -16; // 32-bit signed integer
    unsigned int ua = (unsigned int)a; // Cast ‘a’ to an unsigned integer

    printf("a (Bit Pattern) : ");
    printBits(a); // Print the bit pattern of ‘a’

    printf("Arithmetic Shift (a >> 2) : ");
    printBits(a >> 2); // Print the bit pattern of ‘a’ after arithmetic right shift

    printf("Logical Shift (ua >> 2) : ");
    printBits(ua >> 2); // Print the bit pattern of ‘ua’ after logical right shift

    return 0;
}
```

#### (a)

```bash
+16 = 0000 0000 0000 0000 0000 0000 0001 0000
-17 = 1111 1111 1111 1111 1111 1111 1110 1111
 +1 = 
-16 = 1111 1111 1111 1111 1111 1111 1111 0000
```

#### (b)
**Arithmetic Shift**이므로 부호 비트를 복제
```bash
1111 1111 1111 1111 1111 1111 1111 1100
```

#### (c)
**Logial Shift**이므로 그냥 0을 삽입
```bash
0011 1111 1111 1111 1111 1111 1111 1100
```

#### (d)
- 산술 시프트 (Arithmetic)
    - 숫자의 산술적 의미를 보존
    - MSB를 복제
- 논리 시프트 (Logical)
    - 순수한 비트열의 이동
    - 0을 삽입

### 2.2 Convert
- `void print_int(int x)`
    ```c
    for(int i=0;i<32;i++){
        output[31-i] = '0'; 
        if(x&1){
        output[31-i] = '1'; 
        } 
        x = x >> 1; 
    }
    ```
- `void print_long(long x)`
    ```c
    for(int i=0;i<64;i++){
        output[63-i] = '0'; 
        if(x&1){
        output[63-i] = '1'; 
        } 
        x = x >> 1; 
    }
    ```
- `void print_float(float x)`
    ```c
    union {
        float f;
        unsigned int u;
    } myFloat;
    myFloat.f = x;
    for (int i=0; i<32; i++) {
        output[31-i] = (myFloat.u & 1) ? '1' : '0';
        myFloat.u >>= 1;
    }
    ```
- `void print_double(double x)`
    ```c
    unsigned long myDouble; 
    memcpy(&myDouble, &x, sizeof(double)); 
    for (int i=0; i<64; i++) {
        output[63-i] = (myDouble & 1) ? '1' : '0';
        myDouble >>= 1;
    }
    ```

## 3. Cluster

cite: Google Gemini

### a : sinfo

HPC의 **파티션 및 노드 상태**에 대한 정보

```sh
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
class1       up       1:00      1    mix a05
class1       up       1:00      5  alloc a[00-04]
class1       up       1:00      6   idle a[06-11]
```
- Partition : 제출할 수 있는 노드의 논리적인 그룹
- Avail : 파티션의 사용 가능 여부 [up/down]
- Timelimit : 작업 시간 제한
- Nodes : 특정 상태에 있는 노드의 수
- State
    - mix : 일부 코어는 사용 중
    - alloc : 특정 작업에 의해 할당됨
    - idle : 완전한 유휴 상태
- Nodelist : 해당 상태에 있는 노드들의 목록


### b : squeue

HPC에서 각 **job의 상태를 확인**하는 명령어

```sh
    JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
1647859_0        P1   sample gyeongje  R    1:38:26      1 a00
1647859_1        P1   sample gyeongje  R    1:38:26      1 a00
1647859_2        P1   sample gyeongje  R    1:38:26      1 a01
1647859_3        P1   sample gyeongje  R    1:38:26      1 a01
1647859_4        P1   sample gyeongje  R    1:38:26      1 a02
1647859_5        P1   sample gyeongje  R    1:38:26      1 a02
1647859_6        P1   sample gyeongje  R    1:38:26      1 a03
1647859_7        P1   sample gyeongje  R    1:38:26      1 a03
1647859_8        P1   sample gyeongje  R    1:38:26      1 a04
1647859_9        P1   sample gyeongje  R    1:38:26      1 a04
1647859_10        P1   sample gyeongje  R    1:38:26      1 a05
```
- Jobid : 작업에 부여된 고유 식별자
- Partition: 작업이 할당된 노드 그룹
- Name : 사용자가 작업을 제출할 때 지정한 작업 이름
- User : 작업을 제출한 사용자의 계정 이름
- ST : 작업의 현재 상태
    - R : Running
    - PD : Pending
- Time : 작업이 실행된 시간
- Nodes : 작업에 할당된 노드의 수
- Nodelist : 작업이 실행되는 노드의 이름

### c : srun

- srun -p class1 -N 2 hostname
    ```sh
    srun: job 1648066 queued and waiting for resources
    srun: job 1648066 has been allocated resources
    a09
    a10
    ```
    - `srun` : slurm에서 작업을 실행하기 위한 명령어
    - `-p class1` : 작업을 제출할 파티션
    - `-N 2` : 작업에 할당할 노드 수
    - `hostname` : 할당된 각 노드에서 실행할 명령어
        - 할당된 노드가 `a09`와 `a10` 호스트에서 실행되었음을 알 수 있다. 
- 그냥 `hostname` -> `login2`

### d : lscpu

명령어 `lscpu`와 `srun -p class1 -N 1 lscpu`가 다른 이유는
명령어가 서로 다른 물리적 서버에서 실행되었기 때문이다. 

첫번째 `lscpu`는 로그인 노드의 CPU 정보를, 두번째
`srun ... lscpu`는 계산 노드의 CPU 정보를 보여준다. 

두 명령어가 실행된 위치가 다르기 때문에 출력 결과가 다르다.
일반적으로 HPC 환경에서는 무거운 계산은 계산 노드에서 수행하는데,
해상 서버는 로그인 노드보다 계산 노드가 더 많은
코더와 스레드를 가진 고사양 CPU를 장착하고 있다. 

#### `lscpu` 명령어

현재 접속해 있는 로그인 노드 `login2`의 
하드웨어 사양을 보여준다. 

```sh
Architecture:                    x86_64
CPU op-mode(s):                  32-bit, 64-bit
Byte Order:                      Little Endian
Address sizes:                   46 bits physical, 48 bits virtual
CPU(s):                          20
On-line CPU(s) list:             0-19
Thread(s) per core:              1
Core(s) per socket:              10
Socket(s):                       2
NUMA node(s):                    2
Vendor ID:                       GenuineIntel
CPU family:                      6
Model:                           85
Model name:                      Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz
Stepping:                        7
CPU MHz:                         1000.032
CPU max MHz:                     3200.0000
CPU min MHz:                     1000.0000
BogoMIPS:                        4800.00
Virtualization:                  VT-x
L1d cache:                       640 KiB
L1i cache:                       640 KiB
L2 cache:                        20 MiB
L3 cache:                        27.5 MiB
NUMA node0 CPU(s):               0-9
NUMA node1 CPU(s):               10-19
Vulnerability Itlb multihit:     KVM: Vulnerable
Vulnerability L1tf:              Not affected
Vulnerability Mds:               Not affected
Vulnerability Meltdown:          Not affected
Vulnerability Spec store bypass: Mitigation; Speculative Store Bypass disabled via prctl and 
                                 seccomp
Vulnerability Spectre v1:        Mitigation; usercopy/swapgs barriers and __user pointer sani
                                 tization
Vulnerability Spectre v2:        Mitigation; Enhanced IBRS, IBPB conditional, RSB filling
Vulnerability Srbds:             Not affected
Vulnerability Tsx async abort:   Mitigation; TSX disabled
Flags:                           fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmo
                                 v pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe 
                                 syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon p
                                 ebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf
                                  pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 s
                                 dbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe p
                                 opcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm a
                                 bm 3dnowprefetch cpuid_fault epb cat_l3 cdp_l3 invpcid_singl
                                 e ssbd mba ibrs ibpb stibp ibrs_enhanced tpr_shadow vnmi fle
                                 xpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep
                                  bmi2 erms invpcid cqm mpx rdt_a avx512f avx512dq rdseed adx
                                  smap clflushopt clwb intel_pt avx512cd avx512bw avx512vl xs
                                 aveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_t
                                 otal cqm_mbm_local dtherm ida arat pln pts hwp hwp_act_windo
                                 w hwp_epp hwp_pkg_req pku ospke avx512_vnni md_clear flush_l
                                 1d arch_capabilities
```

#### `srun -p class1 -N 1 lscpu` 명령어

`srun` 명령어를 이용해서
class1이라는 파티션 (노드 그룹)에서 1개의 노드를 할당받아
`lscpu` 명령어를 수행한다. 

```
srun: job 1648071 queued and waiting for resources
srun: job 1648071 has been allocated resources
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
CPU MHz:                         1138.442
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
