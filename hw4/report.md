# HW4 

2021-10585 설한동

## 4-1 GPU 정보 확인하기

### (a)

```
(a) (4점) 다음 커맨드들의 의미와 실행 결과를 답하라. (결과가 너무 길면 적당히 앞부분만 잘라서 첨부.)
srun --partition=class1 --gres=gpu:4 nvidia-smi
srun --partition=class1 --gres=gpu:4 nvidia-smi -q
srun --partition=class1 --gres=gpu:4 clinfo
```

`srun --partition=class1 -gres=gpu:4 nvidia-smi`에서는 **slurm workload manager**를 사용하여
`class1`이라는 파티션에서 GPU 리소스 4개를 요청한 뒤, 할당된 노드에서 `nvidia-smi` 명령어를 실행합니다. 

`-q`(Query) 플래그를 이용하면 GPU의 상태를 훨씬 더 상세한 목록 형식으로 보여줍니다. 

실행 결과 모든 GPU는 완전히 유휴 상태(IDLE)이였습니다 .
 - `Memory-Usage` : `0MiB / 24576MiB`
 - `GPU-Util` : `0%`
 - `Process` : `No running processes found`

```sh
shpc059@login2:~$ srun --partition=class1 --gres=gpu:4 nvidia-smi
srun: job 1787971 queued and waiting for resources
srun: job 1787971 has been allocated resources
Sat Nov  1 13:06:54 2025       
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 520.61.05    Driver Version: 520.61.05    CUDA Version: 11.8     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA TITAN RTX    On   | 00000000:18:00.0 Off |                  N/A |
| 41%   31C    P8    30W / 280W |      0MiB / 24576MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
|   1  NVIDIA TITAN RTX    On   | 00000000:3B:00.0 Off |                  N/A |
| 41%   26C    P8    15W / 280W |      0MiB / 24576MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
|   2  NVIDIA TITAN RTX    On   | 00000000:86:00.0 Off |                  N/A |
| 41%   26C    P8    14W / 280W |      0MiB / 24576MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
|   3  NVIDIA TITAN RTX    On   | 00000000:AF:00.0 Off |                  N/A |
| 41%   26C    P8    19W / 280W |      0MiB / 24576MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
                                                                               
+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
|  No running processes found                                                 |
+-----------------------------------------------------------------------------+
shpc059@login2:~$ 
```

```sh
shpc059@login2:~$ srun --partition=class1 --gres=gpu:4 nvidia-smi -q
srun: job 1787982 queued and waiting for resources
srun: job 1787982 has been allocated resources

==============NVSMI LOG==============

Timestamp                                 : Sat Nov  1 13:07:43 2025
Driver Version                            : 520.61.05
CUDA Version                              : 11.8

Attached GPUs                             : 4
GPU 00000000:18:00.0
    Product Name                          : NVIDIA TITAN RTX
    Product Brand                         : Titan
    Product Architecture                  : Turing
    Display Mode                          : Disabled
    Display Active                        : Disabled
    Persistence Mode                      : Enabled
(...)
GPU 00000000:3B:00.0
    Product Name                          : NVIDIA TITAN RTX
    Product Brand                         : Titan
    Product Architecture                  : Turing
    Display Mode                          : Disabled
    Display Active                        : Disabled
    Persistence Mode                      : Enabled
(...)
```

`srun --partition=class1 --gres=gpu:4 clinfo`에서는 이전과 동일하게
GPU를 할당받은 후, **해당 시스템에서 사용 가능한 OpenCL** 플랫폼과 장치(CPU, GPU)의
모든 상태 정보를 출력합니다. 

nvidia-smi가 **NVIDIA** 드라이버와 하드웨어 상태를 보여준다면,
`clinfo`는 **OpenCL API** 관점에서 시스템을 점검합니다. 

```sh
shpc059@login2:~$ srun --partition=class1 --gres=gpu:4 clinfo
srun: job 1788036 queued and waiting for resources
srun: job 1788036 has been allocated resources
Number of platforms                               1
  Platform Name                                   NVIDIA CUDA
  Platform Vendor                                 NVIDIA Corporation
  Platform Version                                OpenCL 3.0 CUDA 11.8.88
  Platform Profile                                FULL_PROFILE
  Platform Extensions                             cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_fp64 cl_khr_3d_image_writes cl_khr_byte_addressable_store cl_khr_icd cl_khr_gl_sharing cl_nv_compiler_options cl_nv_device_attribute_query cl_nv_pragma_unroll cl_nv_copy_opts cl_nv_create_buffer cl_khr_int64_base_atomics cl_khr_int64_extended_atomics cl_khr_device_uuid cl_khr_pci_bus_info cl_khr_external_semaphore cl_khr_external_memory cl_khr_external_semaphore_opaque_fd cl_khr_external_memory_opaque_fd
  Platform Host timer resolution                  0ns
  Platform Extensions function suffix             NV

  Platform Name                                   NVIDIA CUDA
Number of devices                                 4
  Device Name                                     NVIDIA TITAN RTX
(...)
```

### (b)
```(4점) 실습 서버의 계산 노드에 장착된 GPU의 모델명과 노드당 장착된 GPU의 개수를 답하라.```

`class1` 실습환경은 각각 4개의 노드를 가지고 있으며, 
각 노드는 4개의 NVIDIA TITAN RTX GPU를 가집니다. 

```
shpc059@login2:~$ sinfo -N -p class1 -o "%N %G"
NODELIST GRES
a00 gpu:titan:4(S:0-1)
a01 gpu:titan:4(S:0-1)
a02 gpu:titan:4(S:0-1)
a03 gpu:titan:4(S:0-1)

shpc059@login2:~$ srun --partition=class1 --gres=gpu:4 nvidia-smi -L
srun: job 1788128 queued and waiting for resources
srun: job 1788128 has been allocated resources
GPU 0: NVIDIA TITAN RTX (UUID: GPU-ef63da6e-9610-12a6-74dd-d2eb0664c72f)
GPU 1: NVIDIA TITAN RTX (UUID: GPU-df9b7df5-9b8f-89fe-c0ba-889387b644da)
GPU 2: NVIDIA TITAN RTX (UUID: GPU-7b89e36f-3c80-f858-cc03-100c01107885)
GPU 3: NVIDIA TITAN RTX (UUID: GPU-3e58407d-8f87-81e1-31be-43ce9893cf8e)
```

### (c) (d)
```
(4점) 실습 서버의 계산 노드에 장착된 GPU 하나의 메모리 크기를 MiB 단위로 답하라. (MiB: 220 bytes,
MB: 106 bytes)
(4점) 실습 서버의 계산 노드에 장착된 GPU의 maximum power limit(W)과 maximum SM clock speed
(Mhz)를 답하라.
```

GPU Memory Size (MiB) : 24576 MiB  
Maximum power limit (W): 320.00 W  
Maximum SM clock speed (Mhz): 2100 MHz  

```
shpc059@login2:~$ srun --partition=class1 --gres=gpu:1 nvidia-smi -q
    FB Memory Usage
        Total                             : 24576 MiB
        Reserved                          : 355 MiB
        Used                              : 0 MiB
        Free                              : 24220 MiB
    Power Readings
        Power Management                  : Supported
        Power Draw                        : 31.59 W
        Power Limit                       : 280.00 W
        Default Power Limit               : 280.00 W
        Enforced Power Limit              : 280.00 W
        Min Power Limit                   : 100.00 W
        Max Power Limit                   : 320.00 W
    Max Clocks
        Graphics                          : 2100 MHz
        SM                                : 2100 MHz
        Memory                            : 7001 MHz
        Video                             : 1950 MHz
```

### (e)

```
(e) (4점) 실습 서버의 계산 노드에 장착된 GPU를 OpenCL을 이용해 사용할 때 Max work item dimension,
Max work item size, Max work group size 를 답하라.
```

Max work item dimensions: 3  
Max work item sizes: 1024x1024x64  
Max work group size: 1024  

```
srun --partition=class1 --gres=gpu:4 clinfo
  Max work item dimensions                        3
  Max work item sizes                             1024x1024x64
  Max work group size                             1024
```

## 4-2 코드

### 병렬화 방식
본 코드는 타일링 기법을 사용한 2D 병렬화 방식입니다. 

- 최종 행렬 C(M x N)를 계산하기 위해 2차원(Row, Column)으로 "일꾼(work-item)" 그리드를 생성합니다.
- 일꾼들을 local_work_size (32x32) 크기의 "팀(work-group)"으로 그룹화합니다. 각 팀은 C 행렬의 32x32 크기 타일 하나를 계산합니다.
```c
const int global_col_vec = get_global_id(0);
const int global_row = get_global_id(1);
const int local_col = get_local_id(0); 
const int local_row = get_local_id(1);
```
- 팀(32x32=1024명)의 일꾼들은 느린 전역(Global) 메모리에서 A와 B의 타일을 Local 메모리(A_tile, B_tile)로 협력하여 복사합니다.
```c
int A_r = global_row;
int A_c = t + local_col;
if (A_r < M && A_c < K) {
    A_tile[local_row][local_col] = A[A_r * K + A_c];
} else {
    A_tile[local_row][local_col] = 0.0f;
}

int B_r = t + local_row;
int B_c_vec = get_group_id(0) * TS_N + local_col;
int B_c = B_c_vec * WPT_N; 

if (B_r < K) {
    float4 temp_b = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    if (B_c + 0 < N) temp_b.s0 = B[B_r * N + B_c + 0];
    if (B_c + 1 < N) temp_b.s1 = B[B_r * N + B_c + 1];
    if (B_c + 2 < N) temp_b.s2 = B[B_r * N + B_c + 2];
    if (B_c + 3 < N) temp_b.s3 = B[B_r * N + B_c + 3];
    B_tile[local_row][local_col] = temp_b;
} else {
    B_tile[local_row][local_col] = (float4)(0.0f);
}
```
- 모든 팀원이 공유 메모리 로딩을 마칠 때까지 대기(work_group_barrier)한 후, 모든 계산은 매우 빠른 공유 메모리상에서 수행됩니다.
```c
for (int k = 0; k < TS_K; ++k) {
    float a_val = A_tile[local_row][k];
    float4 b_vec = B_tile[k][local_col];
    sum = fma(a_val, b_vec, sum);
}
```
- 이 과정을 K 차원 전체에 대해 타일 단위로 반복(for (int t = ...) 루프)하여 sum에 결과를 누적합니다.

### matmul.c

1) matmul_initialize 

- clGetPlatformIDs: 시스템에 설치된 Nvidia OpenCL 플랫폼을 찾습니다.
- clGetDeviceIDs: 플랫폼에서 사용 가능한 GPU 디바이스를 찾습니다.
- clCreateContext: 디바이스를 관리할 수 있는 OpenCL 컨텍스트(실행 환경)를 생성합니다.
- clCreateCommandQueue: GPU에 명령을 전달할 통로인 커맨드 큐를 생성합니다.
- create_and_build_program_with_source: "kernel.cl" 파일을 읽어 GPU가 이해할 수 있는 코드로 컴파일합니다
- clCreateKernel: 컴파일된 프로그램에서 실제 실행할 sgemm 커널(함수)을 추출합니다.
- clCreateBuffer: A, B, C 행렬 데이터를 저장할 GPU 전용 메모리 버퍼(a_d, b_d, c_d)를 할당합니다.

2) matmul

- clEnqueueWriteBuffer: CPU 메모리(A, B)의 데이터를 GPU 메모리(a_d, b_d)로 복사하라고 명령합니다 
- clSetKernelArg: sgemm 커널에 필요한 인자(버퍼 주소, M, N, K 값)를 설정합니다.
- clEnqueueNDRangeKernel: GPU 커널 실행을 명령합니다. 이때 전체 일꾼 수(global_work_size)와 팀당 일꾼 수(local_work_size)를 지정하여 병렬화 방식을 결정합니다.
- clEnqueueReadBuffer: GPU의 계산 결과(c_d)를 다시 CPU 메모리(C)로 복사해옵니다

3) matmul_finalize

- clReleaseMemObject: GPU 메모리 버퍼(a_d, b_d, c_d)를 해제합니다.
- clReleaseKernel: 커널 객체를 해제합니다.
- clReleaseProgram: 컴파일된 프로그램 객체를 해제합니다.
- clReleaseCommandQueue: 커맨드 큐를 해제합니다.
- clReleaseContext: OpenCL 컨텍스트를 해제합니다.

OpenCL을 이용한 코딩의 과정에서 ChatGPT의 도움을 받았습니다. 