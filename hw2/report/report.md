# HW2 : 2021-10585 설한동

## 1번 : Theoretical Peak Performance of CPU

### 1-1번 실습 서버의 계산 노드에 장착된 CPU의 모델명

`lscpu` => `Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz`

### 1-2번 실습 서버의 계산 노드에 장착된 CPU의 개수 (socket 수)

`lscpu` => `Socket(s): 2`

### 1-3번 base clock frequency와 boost clock frequency

- Base Clock : `lscpu` => `(...) Model name: Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz ` => 2.40GHz
- Boost Clock : `lscpu` => `(...) CPU max MHz: 3200.0000` => 3.20GHz

- 두 종류의 클럭이 있는 이유
  - 평상시에는 **Base Clock**으로 작동하며 전력 소비와 발열을 줄입니다.
  - 높은 성능이 필요할 때는 **Boost Clock**을 이용해 작업을 빠르게 처리합니다.
- Boost Clock 작동 조건
  - CPU의 상태가 안전 한계를 만족할 때 자동으로 작동합니다.
    - 프로세서 온도
    - 전력 소비량
    - 사용 중이 코어 갯수

### 1-4번 CPU 하나의 physical 코어 개수와 logical 코어 개수

- `lscpu`

  - `Thread(s) per core: 1`
  - `Core(s) per socket: 10`

- Physical Core : `(Core(s) per socket)` = 10개
- Logical Core : `(Core(s) per socket) × (Thread(s) per core)` = 10개

- FP32 Theoretical Peak Performance 계산 <= **Physical Core**
  - 물리적인 하드웨어의 최대 성능을 측정해야 하므로
  - **실제 연산 유닛**의 갯수인 물리 코어 수를 기준으로 계산해야 합니다.

### 1-5번 코어당, 클럭당 AVX512 instruction 최대 연산량

1. Instruction 하나 당 연산 개수 : `32 operations/instruction`
   - 하나의 AVX-512 명령어는 `16개`의 FP32 데이터를 처리
     - AVX-512는 `512bit` 길이의 Vector Register를 사용
     - FP32는 `32bit`를 사용하는 부동소수점 데이터 타입
     - `16개 = 512bit / 32bit`
   - `16개 데이터 => 32회 연산`
   - **Fused Multiply-Add** 명령어는 곱셈과 덧셈을 한번에 처리합니다.
   - 하나의 FP32 데이터는 2개의 FLOPs 연산으로 처리합니다.
2. Clock Cylce당 Instruction 갯수: `2 instructions/cycle`
   - Intel의 Cascade Lake 아키텍처입니다.
   - => 코어 당 2개의 AVX-512 FMA 연산 유닛입니다.

```
(Instruction 하나 당 연산 개수) × (Clock Cycle 당 Instruction 개수)
 = 32 FP32 operations/instruction × 2 instructions/cycle
 = 64 FP32 operations/cycle
```

### 1-6번 theoretical peak performance

```
(CPU 소켓 수)×(소켓 당 코어 수)×(Clock Frequency)×(코어 당, 사이클 당 연산 수)
 = (2개)×(10개)×(2.4GHz)×(64개) = 3072 GFLOPS
```

## 2번 : Matrix Multiplication using PThread

### 2-1번 사용된 병렬화 방식

본 보고서에서는 행렬곱을 최대한 빠르게 구현하기 위한 다양한 방식들을 다룹니다.

#### (A) 기본 병렬 구현 (Baseline)

가장 기본적인 병렬 행렬 곱셈 코드입니다.

```c
// matmul_kernel in Version 1
for (int i = rank; i < M; i += num_threads) {
  for (int j = 0; j < N; ++j) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      // C[i][j] += A[i][k] * B[k][j]
      sum += A[i * K + k] * B[k * N + j]; // Problematic access pattern
    }
    C[i * N + j] = sum;
  }
}
```

- **동작 방식**
  - 스레드들이 `C` 행렬의 행(row)을 나누어 계산하는 단순한 방식입니다.
  - `i` 루프가 `i = rank, rank + num_threads, ...` 형태로 진행되어 작업을 분배합니다.
- **메모리 접근 비효율성**
  - `A[i * K + k]` : `k`가 증가함에 따라 메모리상에서 순차적으로 접근되어 캐시 친화적입니다.
  - `B[k * N + j]` : `k`가 1 증가할 때마다 메모리 주소가 `N`만큼 건너뛰게 됩니다.
    - 공간적 지역성(Spatial Locality)을 크게 해치며, CPU 캐시 미스(Cache Miss)를 유발합니다.

#### (B) 행렬 B 전치 (Matrix Transposition)

`B` 행렬의 비효율적인 메모리 접근 문제를 해결하기 위해
**전치 행렬**을 도입합니다.

**`matmul` 함수 내 전치 행렬 `B_t` 생성**:

```c
// Added in matmul() of Version 2
float *B_t = (float *)malloc(N * K * sizeof(float));

for (int k = 0; k < K; ++k) {
    for (int j = 0; j < N; ++j) {
    B_t[j * K + k] = B[k * N + j];
    }
}
```

**`matmul_kernel`에서 `B_t` 사용**:

```diff
- sum += A[i * K + k] * B[k * N + j];
+ sum += A[i * K + k] * B[j * K + k]; // In kernel, B is now B_t
```

- **전치행렬의 효과**
    - `B`를 미리 전치하여 `B_t`를 만듭니다.
  - `B_t[j * K + k]`는 `k`가 증가함에 따라 메모리상에서 순차적으로 접근됩니다.
  - `A`와 `B_t` 모두 순차적으로 접근되면서 캐시 효율이 향상됩니다.
- Avg. throughput: **36.67 GFLOPS**

#### (C) 캐시 블로킹 (Cache Blocking)

![](img3.png)

전치 행렬로 공간적 지역성을 개선했지만, 행렬이 매우 클 경우 캐시에 모든 데이터가 올라가지 못하는 문제가 여전히 발생할 수 있습니다. 이를 해결하기 위해 **캐시 블로킹** 기법을 적용합니다.

- **`matmul_kernel`의 루프 구조 변경**: 3중 루프가 행렬을 `BLOCK_SIZE` 크기의 작은 블록 단위로 순회하는 6중 루프로 변경되었다.

```c
// matmul_kernel in Version 3
#define BLOCK_SIZE 32
...
for (int ii = rank * BLOCK_SIZE; ii < M; ii += num_threads * BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
        for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
            // Inner loops for actual computation on the block
            for (int i = ii; i < ii + BLOCK_SIZE && i < M; ++i) {
                for (int j = jj; j < jj + BLOCK_SIZE && j < N; ++j) {
                    float sum = (kk == 0) ? 0.0f : C[i * N + j];
                    for (int k = kk; k < kk + BLOCK_SIZE && k < K; ++k) {
                        sum += A[i * K + k] * B[j * K + k];
                    }
                    C[i * N + j] = sum;
                }
            }
        }
    }
}
```


- **캐시 블로킹**
  - CPU 캐시에 들어갈 만큼 작은 크기의 부분 행렬(블록)에 대한 계산을 먼저 완료합니다.
  - 특정 데이터 블록이 캐시에 로드되었을 때, 캐시에서 쫓겨나기 전에 최대한 많이 재사용됩니다.
  - 시간적 지역성(Temporal Locality)이 개선됩니다.
- Avg. throughput: **40.99 GFLOPS**

#### (D) SIMD (AVX) 벡터화 도입

CPU가 한 번에 여러 개의 데이터에 대해 동일한 연산을 수행할 수 있도록 하는 **SIMD(Single Instruction, Multiple Data)** 기법을 적용하여 계산 자체를 가속화합니다. 여기서는 256비트 AVX(Advanced Vector Extensions)를 사용합니다.

- `k`에 대한 스칼라(scalar) 연산 루프가 AVX 내장 함수(intrinsics)를 사용한 벡터(vector) 연산으로 대체됩니다. 

```c
// Innermost loops in matmul_kernel of Version 4
#include <immintrin.h>
...
__m256 sum_vec = _mm256_setzero_ps(); // Vector accumulator
int k = kk;
for (; k + 7 < k_end; k += 8) { // Process 8 floats at a time
    __m256 a_vec = _mm256_loadu_ps(&A[i * K + k]);
    __m256 b_vec = _mm256_loadu_ps(&B_t[j * K + k]);

    // Fused Multiply-Add: sum_vec = (a_vec * b_vec) + sum_vec
    sum_vec = _mm256_fmadd_ps(a_vec, b_vec, sum_vec);
}

// Horizontal sum of the vector result
float partial_sum[8];
_mm256_storeu_ps(partial_sum, sum_vec);
float scalar_sum = partial_sum[0] + ... + partial_sum[7];

// Handle remaining elements
for (; k < k_end; ++k) { ... }

C[i * N + j] += scalar_sum;
```


- 32비트 float 8개를 담을 수 있는 256비트 AVX 레지스터(`__m256`)를 사용합니다.
- `_mm256_fmadd_ps` 명령어 하나로 8개의 곱셈과 8개의 덧셈을 동시에 수행하여 연산 처리량을 극대화합니다.
- Avg. throughput: **94.89 GFLOPS**


#### (E) 블록 크기 튜닝


**`BLOCK_SIZE` 상수 변경**:
```diff
- #define BLOCK_SIZE 32
+ #define BLOCK_SIZE 128
```

- 하드웨어에 적합한 블록 크기를 찾아 성능이 향상되었습니다.  
- Avg. throughput: **135.56 GFLOPS**

#### (F) SIMD 로직 및 누적 방식 개선

벡터 레지스터의 수평 합(horizontal sum)을 효율적인 내장 함수로 구현하고, 결과 행렬 `C`의 누적 방식을 변경합니다.


1.  효율적인 수평 합산 함수 `hsum_avx`를 도입했습니다. 

`_mm256_storeu_ps` 후 수동으로 덧셈하는 것보다 `_mm_hadd_ps` 같은 내장 함수를 사용하는 것이 더 효율적입니다. 

```c
// Added in Version 6
static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}
```

2.  `memset`으로 `C`를 초기화하는 대신, `kk` 루프의 첫 번째 반복에서 값을 덮어쓰고 이후부터 더하도록 변경했습니다.

`matmul` 함수 시작 시 거대한 `C` 행렬 전체를 `memset`으로 초기화하는 오버헤드를 없애고, 커널 내에서 `kk==0` 조건으로 첫 값을 할당하여 불필요한 초기화 작업을 제거했습니다.

```diff
- C[i * N + j] += scalar_sum;
+ if (kk == 0) {
+   C[i * N + j] = sum;
+ } else {
+   C[i * N + j] += sum;
+ }
```
- Avg. throughput: **154.18 GFLOPS**

#### (G) 루프 언롤링 (Loop Unrolling)

**`matmul_kernel`의 `i` 루프 구조 변경**: `i`를 1씩 증가시키는 대신, 4씩 증가시키며 4개의 `sum_vec` 레지스터를 사용하여 4개 행의 결과를 동시에 계산합니다.
```c
// i-loop in matmul_kernel of Version 7
int i = ii;
// Process 4 rows at a time
for (; i + 3 < i_end; i += 4) {
    for (int j = jj; j < j_end; ++j) {
        // Vector accumulators for 4 dot products
        __m256 sum_vec0 = _mm256_setzero_ps();
        __m256 sum_vec1 = _mm256_setzero_ps();
        // ... sum_vec2, sum_vec3

        const float *b_col = &B_t[j * K];
        for (int k = kk; k + 7 < k_end; k += 8) {
            __m256 b_vec = _mm256_loadu_ps(b_col + k);

            // Load A's data for 4 different rows
            __m256 a_vec0 = _mm256_loadu_ps(&A[(i + 0) * K + k]);
            sum_vec0 = _mm256_fmadd_ps(a_vec0, b_vec, sum_vec0);

            __m256 a_vec1 = _mm256_loadu_ps(&A[(i + 1) * K + k]);
            sum_vec1 = _mm256_fmadd_ps(a_vec1, b_vec, sum_vec1);
            // ... for a_vec2, a_vec3
        }
        // ... horizontal sum and store for all 4 results
    }
}
// Handle remaining rows (if not a multiple of 4)
for (; i < i_end; ++i) { ... }
```

- `B_t`에서 `b_vec`를 한 번 로드하여 4개의 `A` 벡터(`a_vec0` \~ `a_vec3`)와의 연산에 재사용합니다. 
    - 메모리 로드 횟수를 줄여줍니다. 
    - 서로 독립적인 연산(4개의 `fmadd`)이 많아져 CPU가 명령어 수준 병렬성(Instruction-Level Parallelism, ILP)을 활용하기 용이해집니다.
- 데이터 재사용 및 ILP 극대화로 성능이 향상되었습니다. 
- Avg. throughput: **220.16 GFLOPS**

#### (H) 전치 행렬 생성 최적화 (Tiling)

이제 행렬 곱셈 커널 자체의 성능이 매우 높아졌기 때문에, 연산 시작 전 `B` 행렬을 전치하는 과정이 병목이 될 수 있습니다. 이 전치 과정 또한 캐시 블로킹(타일링)을 적용하여 최적화합니다.


```c
// New function in Version 8, replacing the old transpose loop
void transpose_B_optimized(float *B_t, const float *B, int N, int K) {
    const int TILE_SIZE = 64;
    for (int k = 0; k < K; k += TILE_SIZE) {
        for (int j = 0; j < N; j += TILE_SIZE) {
            // Transpose a TILE_SIZE x TILE_SIZE block
            for (int ki = k; ki < k_end; ++ki) {
                for (int ji = j; ji < j_end; ++ji) {
                    B_t[ji * K + ki] = B[ki * N + ji];
                }
            }
        }
    }
}
```

- Avg. throughput: **278.67 GFLOPS**


#### (I) 전치 행렬 생성 최적화 (AVX)

전치 과정을 AVX를 사용하여 더욱 가속화합니다. 8x8 크기의 블록을 레지스터 내에서 직접 전치하여 메모리 접근을 최소화합니다.

**AVX 기반 8x8 전치 커널 도입**: `unpack`, `shuffle`, `permute` 등 SIMD 명령어를 조합하여 8개의 행 벡터를 8개의 열 벡터로 변환하는 `transpose_8x8_avx` 함수를 구현하고, 이를 활용해 `transpose_B_avx` 함수를 작성했습니다.

```c
// Core of the transpose_8x8_avx function in Version 9
// Level 1: unpack
__t0 = _mm256_unpacklo_ps(row0, row1);
__t1 = _mm256_unpackhi_ps(row0, row1);
__t2 = _mm256_unpacklo_ps(row2, row3);
__t3 = _mm256_unpackhi_ps(row2, row3);
__t4 = _mm256_unpacklo_ps(row4, row5);
__t5 = _mm256_unpackhi_ps(row4, row5);
__t6 = _mm256_unpacklo_ps(row6, row7);
__t7 = _mm256_unpackhi_ps(row6, row7);
// Level 2: shuffle
__tt0 = _mm256_shuffle_ps(__t0,__t2,_MM_SHUFFLE(1,0,1,0));
__tt1 = _mm256_shuffle_ps(__t0,__t2,_MM_SHUFFLE(3,2,3,2));
__tt2 = _mm256_shuffle_ps(__t1,__t3,_MM_SHUFFLE(1,0,1,0));
__tt3 = _mm256_shuffle_ps(__t1,__t3,_MM_SHUFFLE(3,2,3,2));
__tt4 = _mm256_shuffle_ps(__t4,__t6,_MM_SHUFFLE(1,0,1,0));
__tt5 = _mm256_shuffle_ps(__t4,__t6,_MM_SHUFFLE(3,2,3,2));
__tt6 = _mm256_shuffle_ps(__t5,__t7,_MM_SHUFFLE(1,0,1,0));
__tt7 = _mm256_shuffle_ps(__t5,__t7,_MM_SHUFFLE(3,2,3,2));
// ...
// Level 3: permute
row0 = _mm256_permute2f128_ps(__tt0, __tt4, 0x20);
row1 = _mm256_permute2f128_ps(__tt1, __tt5, 0x20);
row2 = _mm256_permute2f128_ps(__tt2, __tt6, 0x20);
row3 = _mm256_permute2f128_ps(__tt3, __tt7, 0x20);
row4 = _mm256_permute2f128_ps(__tt0, __tt4, 0x31);
row5 = _mm256_permute2f128_ps(__tt1, __tt5, 0x31);
row6 = _mm256_permute2f128_ps(__tt2, __tt6, 0x31);
row7 = _mm256_permute2f128_ps(__tt3, __tt7, 0x31);
// ...
```

- 8x8=64개의 원소를 레지스터로 읽어들인 후, 메모리 접근 없이 레지스터 간 데이터 재배열만으로 전치를 수행합니다. 이는 지연 시간이 매우 긴 메모리 I/O를 최소화하고 CPU의 연산 능력을 최대한 활용하는 효율적인 방법입니다.
- 전처리 시간이 더욱 단축되어 미세한 성능 향상을 가져왔습니다 
- Avg. throughput: **287.76 GFLOPS**

#### (J) 마이크로 커널 (Outer-Product) 도입

최적화의 패러다임을 전환합니다. `B`를 전치하고 내적(dot-product)을 계산하는 방식에서 벗어나, **전치 없이 외적(outer-product) 기반의 마이크로 커널**을 사용하는 방식으로 변경합니다. 이는 BLAS와 같은 고성능 라이브러리의 핵심 아이디어입니다.


1.  **전치 행렬 생성 코드 제거**: `matmul` 함수에서 `B_t`를 생성하는 모든 코드가 사라졌습니다.
2.  **`micro_kernel_4x8` 함수 도입**: 4x8 크기의 `C` 블록을 계산하는 고도로 최적화된 커널입니다. `A`의 열 요소(스칼라)와 `B`의 행 요소(벡터)의 외적을 누적하여 계산합니다.

    ```c
    // micro_kernel_4x8 in Version 10
    static void micro_kernel_4x8(...) {
        __m256 c_regs[MR]; // 4 registers for a 4x8 block of C
        // ... load or zero c_regs ...

        for (int k = 0; k < K; ++k) {
            // 1. Load a 1x8 vector from B's row
            __m256 b_vec = _mm256_loadu_ps(b_ptr);

            // 2. Load scalars from A's column and broadcast
            __m256 a0_br = _mm256_set1_ps(a_ptr[0 * lda]);
            __m256 a1_br = _mm256_set1_ps(a_ptr[1 * lda]);
            // ... a2_br, a3_br

            // 3. FMA: C_4x8 += A_col_4x1 * B_row_1x8
            c_regs[0] = _mm256_fmadd_ps(a0_br, b_vec, c_regs[0]);
            c_regs[1] = _mm256_fmadd_ps(a1_br, b_vec, c_regs[1]);
            // ... for c_regs[2], c_regs[3]

            a_ptr++; b_ptr += ldb;
        }
        // ... store c_regs back to C matrix ...
    }
    ```

- 이 방식은 **레지스터 사용을 극대화**합니다. 
    - `C`의 4x8=32개 값은 `k` 루프가 도는 내내 4개의 AVX 레지스터에 상주하며, 메모리 로드/스토어는 `k` 루프가 시작할 때 한 번, 끝날 때 한 번만 발생합니다. 
    - `B`의 데이터는 순차적으로 스트리밍되고, `A`의 데이터는 `_mm256_set1_ps` (broadcast) 명령을 통해 효율적으로 재사용됩니다. 
    - 전치 오버헤드가 없고, 메모리 접근 패턴도 매우 효율적입니다.
- Avg. throughput: **469.82 GFLOPS**

#### (K) 메모리 패킹 (Memory Packing)

마지막 최적화 단계로, 마이크로 커널이 항상 연속적인 메모리에 접근하도록 **메모리 패킹**을 도입합니다. 이는 캐시 블로킹의 효과를 극대화하고 TLB(Translation Lookaside Buffer) 미스를 줄여줍니다.


1.  **`pack_A_panel`, `pack_B_panel` 함수 추가**:
    - `pack_A_panel`: 마이크로 커널이 열 방향으로 순차 접근할 수 있도록 `A` 블록의 데이터 레이아웃을 재배치하여 `packed_A` 버퍼에 복사합니다.
    - `pack_B_panel`: `B` 블록을 단순히 연속된 메모리 공간(`packed_B`)으로 복사합니다.
2.  **`matmul_kernel`에서 패킹 수행**: 마이크로 커널을 호출하기 전에, 현재 처리할 `A`와 `B`의 블록을 `packed_A`, `packed_B` 버퍼로 복사합니다.

    ```c
    // In matmul_kernel of Final Version
    // For each block (ii, jj, kk):
    pack_A_panel(&A[ii * K + kk], packed_A, M_block_dim, K_block_dim, K);
    pack_B_panel(&B[kk * N + jj], packed_B, K_block_dim, N_block_dim, N);

    // Call micro_kernel with packed buffers
    micro_kernel_4x8(K_block_dim, &packed_A[...], &packed_B[...], ...);
    ```

3.  **루프 순서 변경**: 데이터 지역성을 높이기 위해 `jj` 루프와 `kk` 루프의 순서를 변경했습니다 (`i-k-j` 루프 순서). `A`의 패널을 한 번 패킹한 후, `N` 방향으로 순회하며 재사용할 수 있습니다.

- **개선 원리**: 블록 내에서도 원래 행렬의 데이터는 메모리상에 비연속적으로 존재할 수 있습니다. (예: `A` 블록의 다음 행은 `K`만큼 떨어져 있음). 
    - 데이터를 작은 연속 버퍼로 미리 복사(패킹)해두면, 가장 성능에 민감한 마이크로 커널은 항상 완벽하게 순차적인 데이터에 접근하게 됩니다. 
    - 이는 캐시 및 TLB 성능을 최상으로 끌어올리며, 복잡한 주소 계산을 단순화하는 효과도 있습니다.
- **효과**: 패킹 오버헤드가 있지만, 마이크로 커널에서의 성능 향상 효과가 이를 상쇄하고도 남아 최종적으로 **최고 성능**을 달성했습니다 
- Avg. throughput: **505.41 GFLOPS**

#### 성능의 변천사

<img src="img.png" width="500">

| 버전 | 핵심 최적화 기법              | 평균 성능(GFLOPS) |
| :--- | :---------------------------- | :----------------- |
| 1    | 기본 병렬 구현                | (매우 느림)        |
| 2    | 행렬 전치 (Transpose)         | 36.67              |
| 3    | 캐시 블로킹 (Blocking)        | 40.99              |
| 4    | SIMD 벡터화 (AVX)             | 94.89              |
| 5    | 블록 크기 튜닝                | 135.56             |
| 6    | SIMD 로직 개선                | 154.18             |
| 7    | 루프 언롤링 (Unrolling)       | 220.16             |
| 8    | 전치 최적화 (Tiling)          | 278.67             |
| 9    | 전치 최적화 (AVX)             | 287.76             |
| 10   | 마이크로 커널 (Outer-Product) | 469.82             |
| 11   | 메모리 패킹 (Packing)         | **505.41**         |

#### Citation

위 표에 등장한 최적화 기법들은 
**Google Gemini**와의 대화를 통해 생각하게 된 것임을 밝힙니다. 

### 2-2번 스레드 갯수에 따른 행렬곱 성능

<img src="img2.png" width="500px">

| 스레드 개수 | 평균 처리량 (GFLOPS) |
| :--- | :--- |
| 1 | 35.4 |
| 2 | 68.8 |
| 4 | 131.5 |
| 8 | 253.2 |
| 16 | 386.0  |
| **32** | **526.7**  |
| 64 | 518.2  |
| 128 | 519.0  |
| 256 | 498.2  |


* **초기 성능 향상의 이유**
    - 행렬 곱셈은 각 원소를 독립적으로 계산할 수 있어 병렬화에 매우 유리한 작업입니다. 
    - 사용 가능한 물리적 CPU 코어 수까지 스레드를 늘리면 
    - 스레드 수에 비례하여 더 많은 연산을 동시에 처리할 수 있습니다. 

* **성능 포화 및 저하의 이유**:
    - 물리적 코어의 한계
        - 셸 스크립트는 `numactl`을 통해 작업을 **64개의 물리적 CPU 코어**에 바인딩합니다. 
        - 스레드 수가 이를 초과하면, 하나의 코어가 여러 스레드를 번갈아 처리해야 하는 **컨텍스트 스위칭**이 발생합니다. 
    - 메모리 대역폭 병목
        - 모든 CPU 코어가 동시에 **메모리**에서 데이터를 읽고 쓰려고 경쟁하면서 
        - 시스템의 메모리 대역폭이 한계에 도달할 수 있습니다. 
    - 스레딩 오버헤드
        - 스레드를 관리하는 **운영체제의 부담**이 스레드 수에 따라 증가합니다. 

* **32개**의 스레드를 사용하는 것이 가장 효율적인 갯수라고 볼 수 있습니다. 

### 2-3번 더 높은 성능을 달성하기 위한 방법

* Peak Performance 대비 최대 **17.15**%의 성능을 보입니다. 
```
이론적 최고 성능 : 3072 GFLOPS
실측 최고 성능 : 스레드 32개 사용 시 526.7GFLOPS
526.7 GFLOPS / 3072 GFLOPS = 17.15%
``` 

* 개선 방안
    - **AVX-512 명령어셋**을 활용할 수 있습니다. 
    - 스레드에 작업을 **동적으로 할당**해 일이 먼저 끝난 스레드가 아직 처리되지 않은 블록을 가져와 처리할 수 있습니다. 
        ```c
        #pragma omp parallel for schedule(dynamic, 1)
        for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
            // ... matmul_kernel의 블록 단위 작업 ...
        }
        ```
