# [HW6] 22TFLOPS를 향하여: Hybrid MPI-OpenMP-CUDA 행렬 곱셈 최적화 보고서

2021-10585 설한동

본 보고서는 단일 노드 내 다중 GPU 및 다중 노드 환경에서 대규모 행렬 곱셈(C = AB) 성능을 극대화하기 위한 아키텍처 설계와 최적화 기법을 다룬다. **MPI**를 통한 노드 간 통신, **OpenMP**를 이용한 노드 내 GPU 병렬 제어, 그리고 **CUDA**를 활용한 커널 레벨의 최적화를 유기적으로 결합하였다.

실험 결과, 4개의 노드(총 16개 GPU) 환경에서 M=65536, N=4096, K=4096 연산에 대해 **평균 22,179 GFLOPS**의 성능을 기록하여 목표치(20,000 GFLOPS)를 상회하였다.

## 1\. 아키텍처: 계층적 병렬화 전략 (Hierarchical Parallelism)

전체 시스템은 거대한 작업을 분할하여 정복하는(Divide and Conquer) 계층적 구조로 설계되었다.

  * **Inter-Node (MPI):** 입력 행렬 A를 행(Row) 단위로 분할하여 각 노드에 분배한다. 행렬 B는 모든 노드가 공유(Broadcast)한다.
  * **Intra-Node (OpenMP):** 각 노드에 할당된 워크로드를 다시 4개의 GPU로 분할한다. OpenMP 스레드를 통해 다수의 GPU에 동시에 명령을 발행한다.
  * **Device Level (CUDA):** 각 GPU는 할당받은 부분 행렬에 대해 Tiled Matrix Multiplication을 수행한다.

### 1.1 데이터 분배와 비동기 스트림 파이프라인

데이터 전송 오버헤드를 최소화하기 위해 **Pinned Memory**와 **CUDA Streams**를 적극 활용하였다. `cudaHostRegister`를 통해 호스트 메모리를 페이지 락(Page-locked) 상태로 만들어 PCIe 대역폭을 최대한 활용한다.

```cpp
// [matmul.cu] 호스트 메모리 Pinned 등록
if (h_A_pinned != A) { 
    cudaHostRegister((void*)A, (size_t)M * K * sizeof(float), cudaHostRegisterDefault); 
    h_A_pinned = A; 
}
// ... (B와 C 행렬도 동일하게 등록)
```

MPI 통신과 GPU 연산의 중첩을 위해 비동기 통신(`MPI_Irecv`, `MPI_Isend`)과 비동기 메모리 복사(`cudaMemcpyAsync`)를 사용하여 전체 실행 시간을 단축시켰다.

## 2\. Double Buffering을 적용한 CUDA 커널

성능의 핵심은 단일 GPU 커널의 효율성이다. 본 구현에서는 **Shared Memory Tiling** 기법을 기본으로 하되, 메모리 로드 레이턴시를 감추기 위해 **Double Buffering (Prefetching)** 기법을 적용하였다.

### 2.1 Shared Memory와 Register Tiling

Global Memory 접근 횟수를 줄이기 위해 행렬을 128 * 128 크기의 블록(BM * BN)으로 나누고, 이를 다시 BK=16 크기의 타일로 쪼개어 Shared Memory에 적재한다. 또한, 각 스레드는 8 * 8 (TM * TN) 크기의 결과값을 레지스터에 누적하여 레지스터 재사용성을 극대화했다.

```cpp
// [matmul.cu] Double Buffering을 위한 Shared Memory 선언
// As[2][BK][BM]: 현재 계산 중인 타일(0)과 다음 로드할 타일(1)을 위한 공간
__shared__ float As[2][BK][BM]; 
__shared__ float Bs[2][BK][BN];

float accum[TM][TN] = {0.0f}; // 레지스터에 누적
```

### 2.2 Main Loop: 연산과 로드의 중첩 (Compute-Load Overlap)

커널의 메인 루프에서는 현재 타일(`read_idx`)을 이용해 연산(FMA)을 수행하는 동시에, 다음 타일(`write_idx`)을 Global Memory에서 Shared Memory로 미리 로드한다. 이는 파이프라이닝 효과를 통해 메모리 대역폭 병목을 완화한다.

```cpp
// [matmul.cu] Main Loop
for (int k = BK; k < K; k += BK) {
    
    // 1. 현재 타일(read_idx)로 연산 수행 (Compute)
    #pragma unroll
    for (int i = 0; i < BK; ++i) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                accum[r][c] += As[read_idx][i][threadIdx.y * TM + r] 
                             * Bs[read_idx][i][threadIdx.x * TN + c];
            }
        }
    }

    // 2. 다음 타일(write_idx)을 Global Mem에서 로드 (Prefetch)
    #pragma unroll
    for(int i=0; i<8; ++i) {
        // ... (인덱스 계산 및 경계 검사 후 As[write_idx], Bs[write_idx]에 적재)
    }

    __syncthreads();
    
    // 버퍼 인덱스 스왑
    read_idx ^= 1;
    write_idx ^= 1;
}
```

이 구조를 통해 Warp가 연산을 수행하는 동안, LD/ST 유닛은 다음 데이터를 가져오게 되어 GPU의 자원 활용률(Occupancy)을 높인다.

## 3\. Coalesced Memory Access

Global Memory 접근 시 대역폭 낭비를 막기 위해 **Coalesced Memory Access**가 필수적이다. 본 커널에서는 워프 내 32개의 스레드가 연속된 메모리 주소에 접근하도록 인덱싱을 설계하였다.

```cpp
// [matmul.cu] Global -> Shared 로드 시
int t_idx = tid * 8 + i; 
int row = t_idx / BK; 
int col = t_idx % BK; // 연속된 col 인덱스 접근 유도

// Global Memory 주소 계산 시 col이 가장 안쪽 차원(stride 1)이 되도록 구성
// As[write_idx][col][row] 로 저장할 때 Bank Conflict 최소화 고려
```

로드 과정에서 벡터화된 로드(vectorized load) 효과를 내기 위해 스레드당 8개의 요소를 처리하도록 루프를 언롤링(`padding` 없이 `int8`에 준하는 처리량 확보)하였다. 이는 128-byte 메모리 트랜잭션 효율을 극대화한다.


## 4\. 코드 구현 상세 설명

제출된 `matmul.cu`의 주요 함수들은 다음과 같은 역할을 수행한다.

### 4.1 `matmul_initialize`

MPI 랭크와 노드 수를 확인하고, 각 노드가 처리해야 할 행(M)의 범위를 계산한다. `cudaSetDevice`를 순차적으로 호출하여 노드 내 모든 GPU에 대한 핸들링을 준비하고, 비동기 처리를 위한 `cudaStream_t` 배열을 생성한다.

```cpp
// [matmul.cu] GPU별 자원 할당 및 스트림 생성
for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i)); // 해당 GPU 컨텍스트 활성화
    // ... (부분 행렬 크기에 맞는 메모리 할당)
    CUDA_CALL(cudaStreamCreate(&streams[i])); // 비동기 명령 큐 생성
}
```

### 4.2 `matmul`

실질적인 연산의 오케스트레이션이 일어나는 함수다.

1.  **Host Register:** 입력 포인터를 Pinned Memory로 등록.
2.  **Data Distribution:** `MPI_Scatterv`를 이용해 A 행렬을 각 노드로 분산하고, `MPI_Bcast`로 B 행렬을 공유.
3.  **H2D & Compute:** OpenMP를 이용해 4개의 GPU에 병렬로 작업을 할당. `cudaMemcpyAsync`로 데이터를 보내고, 커널을 런칭한다.
4.  **Gather:** 연산이 끝난 부분 결과 C를 `MPI_Irecv`와 `MPI_Isend`를 통해 루트 랭크로 수집한다.

<!-- end list -->

```cpp
// [matmul.cu] Multi-GPU 병렬 실행 및 비동기 처리
#pragma omp parallel for num_threads(num_devices)
for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    
    // 커널 비동기 실행 (스트림 지정)
    mysgemm_kernel<<<dimGrid, dimBlock, 0, streams[i]>>>(...);

    // 결과 D2H 복사 (비동기)
    CUDA_CALL(cudaMemcpyAsync(dest_ptr, c_d[i], ..., streams[i]));
    
    // 스트림 동기화 (해당 GPU 작업 완료 대기)
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
    
    // ... (MPI 전송 로직)
}
```

### 4.3 `matmul_finalize`

할당된 Pinned Memory를 해제(`cudaHostUnregister`)하고, GPU 메모리(`cudaFree`) 및 생성된 스트림(`cudaStreamDestroy`)을 정리하여 리소스 누수를 방지한다.


## 5\. 성능 실험 결과 및 고찰

### 5.1 실험 환경 및 결과

  * **Problem Size:** M=65536, N=4096, K=4096
  * **Resources:** 4 Nodes, 16 GPUs (NVIDIA TITAN RTX)
  * **Measured Performance:** **22,179.09 GFLOPS**
  * **Avg. Execution Time:** 0.099148 sec

<!-- end list -->

```text
[rank 0] Initializing matrices...Done!
[rank 0] Calculating...(iter=0) 0.099148 sec
Validating...
Result: VALID
[rank 0] Avg. time: 0.099148 sec
[rank 0] Avg. throughput: 22179.096493 GFLOPS
```

API를 공부하고 최적화 기법을 적용하는 과정에서 Gemini의 도움을 받았음을 명시한다. 