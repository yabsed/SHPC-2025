## 과제 5: 고성능 컴퓨팅 보고서

2021-10585
설한동

### 1. Matrix Multiplication Single GPU (matmul_single.cu)

#### 1.1 병렬화 방식
기존 베이스라인 코드는 C 행렬의 원소 하나(i, j)를 스레드 하나가 맡아 K에 대한 루프를 도는 단순한 방식이었습니다.

수정된 코드는 **타일링(Tiling) 기법**을 적용했습니다.
* C 행렬을 32x32 (`TILE_DIM`) 크기의 타일로 분할합니다.
* CUDA 스레드 블록(32x32) 하나가 C 행렬의 타일 하나를 계산합니다.
* 각 스레드 블록은 A와 B 행렬의 해당 하위 행렬(타일)을 전역 메모리에서 공유 메모리(Shared Memory)로 가져옵니다.
* K 차원에 대해 타일 단위로 루프를 돌며, 스레드 블록 내 스레드들은 공유 메모리 상의 데이터를 이용해 C 타일의 값을 부분적으로 계산하고 누적합니다.

#### 1.2 성능 최적화 방법
베이스라인 코드는 K번의 루프마다 전역 메모리에 접근하여 심각한 메모리 대역폭 병목 현상을 유발합니다.

핵심 최적화 전략은 **공유 메모리를 사용한 전역 메모리 접근 최소화**입니다.
1.  **공유 메모리 활용:** `__shared__ float sA[TILE_DIM][TILE_DIM]`와 `sB[TILE_DIM][TILE_DIM]`를 선언하여, 스레드 블록 내 모든 스레드가 접근 가능한 빠른 캐시처럼 활용했습니다.
2.  **데이터 재사용:** 스레드 블록 내 스레드들이 협력하여 `sA`와 `sB` 타일을 공유 메모리로 한 번 로드한 뒤, `TILE_DIM` (32)번의 내적 연산(inner loop) 동안 이 데이터를 재사용합니다.
3.  **동기화:** `__syncthreads()`를 사용하여 모든 스레드가 공유 메모리에 로드를 완료한 후에 계산을 시작하고, 다음 타일 로드 전에 모든 계산이 완료되도록 보장했습니다.
4.  **결과:** 전역 메모리 접근 횟수가 `K`번에서 약 `K / TILE_DIM`번으로 크게 줄어들어, 메모리 대역폭 병목이 완화되고 연산 처리량(GFLOPS)이 크게 향상되었습니다.

#### 1.3 `matmul_single.cu` 함수 및 CUDA API 설명
* **`matmul_initialize`**:
    * `cudaGetDeviceCount(..)`: 사용 가능한 GPU 장치 수를 확인합니다.
    * `cudaMalloc(..)`: GPU 디바이스 전역 메모리에 행렬 A, B, C를 저장할 공간(`a_d`, `b_d`, `c_d`)을 할당합니다.
* **`matmul`**:
    * `cudaMemcpy(.., cudaMemcpyHostToDevice)`: 호스트(CPU) 메모리의 A, B 행렬 데이터를 디바이스(GPU)의 `a_d`, `b_d`로 복사합니다.
    * `matmul_kernel<<<gridDim, blockDim>>>(..)`: 타일링 기법이 적용된 CUDA 커널을 실행합니다. `gridDim`과 `blockDim`은 타일 크기(`TILE_DIM`)에 맞춰 재조정되었습니다.
    * `cudaDeviceSynchronize()`: GPU에서 수행 중인 모든 작업(커널 실행)이 완료될 때까지 호스트(CPU) 스레드를 대기시킵니다.
    * `cudaMemcpy(.., cudaMemcpyDeviceToHost)`: 계산이 완료된 디바이스의 `c_d` 데이터를 호스트의 C 행렬로 복사합니다.
* **`matmul_finalize`**:
    * `cudaFree(..)`: `cudaMalloc`으로 할당했던 모든 디바이스 메모리를 해제합니다.

#### 1.4 CUDA vs. OpenCL
* **CUDA 장점:** NVIDIA GPU에 완벽하게 최적화되어 있으며, cuBLAS, cuDNN 등 풍부한 라이브러리 생태계와 강력한 개발 도구를 제공합니다.
* **OpenCL 장점:** 벤더 중립적 표준으로, NVIDIA GPU뿐만 아니라 AMD, Intel GPU 및 CPU, FPGA 등 다양한 하드웨어에서 코드를 재사용할 수 있는 높은 이식성을 가집니다.

#### 1.5 최적화 실험 결과
* **최종 (Tiling 적용):** (M=16384, N=4096, K=4096 기준) **평균 1946.9 GFLOPS**의 성능을 달성했습니다. 이는 과제 1의 기준(4096^3, 1000 GFLOPS)을 상회하는 성능입니다.

---

### 2. Matrix Multiplication Multi-GPU (matmul_multi.cu)

#### 2.1 병렬화 방식
* **데이터 병렬화 (GPU 간):** 베이스라인과 동일하게, 전체 C 행렬을 **행(M 차원) 기준으로 분할**하여 여러 GPU에 할당합니다. (`Mbegin`, `Mend` 사용)
    * 각 GPU는 C 행렬의 일부 행(`M_local`)을 계산합니다.
    * 행렬 B는 모든 GPU에 복제됩니다.
    * 행렬 A는 각 GPU가 계산에 필요한 부분(`A + Mbegin[i] * K`)만 복사됩니다.
* **커널 병렬화 (GPU 내):** 베이스라인의 단순 커널 대신, 고도로 최적화된 커널을 적용했습니다. (2.2 참고)

#### 2.2 성능 최적화 방법
베이스라인 코드는 각 GPU에 대해 `cudaMemcpy` (동기), `matmul_kernel` (비동기), `cudaDeviceSynchronize` (동기)를 순차적으로 실행하여 GPU 자원을 효율적으로 활용하지 못했습니다.

수정된 코드는 **(1) 커널 자체의 최적화**와 **(2) 호스트 코드의 비동기 최적화**를 모두 수행했습니다.

1.  **커널 최적화 (Intra-GPU):**
    * **타일링 및 공유 메모리:** Single-GPU와 같이 공유 메모리(`sA`, `sB`)를 사용해 전역 메모리 접근을 최소화했습니다.
    * **레지스터 블로킹 (Work-per-thread):** 각 스레드가 C의 단일 원소가 아닌 **8x2 (`WPT_M` x `WPT_N`) 크기의 하위 타일**을 계산하도록 했습니다. 중간 합계 `sum[WPT_M][WPT_N]`는 레지스터에 저장되어 접근 속도를 극대화했습니다.
    * **루프 언롤링 (`#pragma unroll`):** 공유 메모리 로드 및 레지스터 계산 루프에 `unroll`을 적용하여 루프 오버헤드를 제거하고 명령어 수준 병렬성을 높였습니다.

2.  **호스트 최적화 (Inter-GPU Overlap):**
    * **CUDA 스트림 및 이벤트:** 베이스라인의 동기(Synchronous) API 호출을 모두 비동기(Asynchronous) API로 대체했습니다.
    * 각 GPU마다 데이터 복사(A, B) 및 커널 실행을 위한 별도의 스트림(`streams_copy_A`, `streams_copy_B`, `streams_compute`)을 생성했습니다.
    * `cudaMemcpyAsync`를 사용해 H2D(A, B 복사), 커널 실행, D2H(C 복사)를 모두 CPU 블로킹 없이 즉시 요청했습니다.
    * `cudaEvent`를 사용해 H2D 복사 완료 시점을(`event_A_ready`, `event_B_ready`) 추적했습니다.
    * `cudaStreamWaitEvent`를 사용해 커널 스트림(`streams_compute`)이 데이터 복사(A, B)가 완료될 때까지(이벤트 발생 시까지) 대기하도록 의존성을 설정했습니다.
    * **결과:** CPU는 모든 GPU에 작업을 빠르게 할당하고(for 루프가 즉시 완료됨), 각 GPU는 독립적으로 **(H2D 복사)와 (커널 실행)과 (D2H 복사)를 최대한 겹쳐서(Overlap) 수행**하여 총 실행 시간을 획기적으로 단축시켰습니다.

#### 2.3 `matmul_multi.cu` 함수 및 CUDA API 설명
* **`matmul_initialize`**:
    * `cudaSetDevice(i)`: 이후의 CUDA API 호출이 `i`번째 GPU를 대상으로 하도록 설정합니다.
    * `cudaStreamCreate(..)`: 비동기 작업을 수행할 스트림(작업 큐)을 GPU별로 생성합니다.
    * `cudaEventCreate(..)`: 스트림 내 특정 지점의 완료 여부를 기록할 이벤트를 GPU별로 생성합니다.
* **`matmul`**:
    * `cudaMemcpyAsync(.., stream)`: 지정된 스트림에서 메모리 복사를 비동기적으로 수행합니다. (H2D 복사에 `streams_copy_A/B` 사용)
    * `cudaEventRecord(event, stream)`: 해당 스트림의 현재 지점까지 모든 작업이 완료되면 `event`를 기록하도록 예약합니다.
    * `cudaStreamWaitEvent(stream, event, ..)`: `stream`이 `event`가 기록될 때까지 (즉, 다른 스트림의 작업이 완료될 때까지) 대기하도록 설정합니다. (Compute 스트림이 Copy 스트림을 대기)
    * `matmul_kernel<<<..., stream>>>(..)`: 커널을 지정된 `streams_compute` 스트림으로 비동기 실행합니다.
    * `cudaMemcpyAsync(.., streams_compute[i])`: D2H 복사 또한 `streams_compute`에서 수행하여, 커널 실행이 완료된 *후에* 복사가 시작되도록 보장합니다.
    * `cudaStreamSynchronize(stream)`: (모든 작업 할당 루프가 끝난 후) 특정 스트림의 모든 작업이 완료될 때까지 호스트(CPU)를 대기시킵니다.
* **`matmul_finalize`**:
    * `cudaFree(..)`: 모든 GPU의 디바이스 메모리를 해제합니다.
    * `cudaStreamDestroy(..)` / `cudaEventDestroy(..)`: 생성했던 모든 스트림과 이벤트 리소스를 해제합니다.

#### 2.4 최적화 실험 결과
* **최종 (커널 최적화 + 비동기 오버랩):** (M=16384, N=4096, K=4096 기준) 4개의 GPU를 사용하여 **평균 16037.5 GFLOPS**의 성능을 달성했습니다.

### Note

CUDA API의 사용 및 Multi GPU 최적화 과정에서 Google Gemini의 도움을 받았음을 명시합니다. 