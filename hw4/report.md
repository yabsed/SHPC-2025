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
`class1`이라는 파티션에서 GPU 리소스 4개를 요청한 뒤, 할당된 노드에서 `nvidia-smi` 명령어를 실행한다. 

`-q`(Query) 플래그를 이용하면 GPU의 상태를 훨씬 더 상세한 목록 형식으로 보여준다. 

실행 결과 모든 GPU는 완전히 유휴 상태(IDLE)이였다. 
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
모든 상태 정보를 출력한다. 

nvidia-smi가 **NVIDIA** 드라이버와 하드웨어 상태를 보여준다면,
`clinfo`는 **OpenCL API** 관점에서 시스템을 점검한다. 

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
각 노드는 4개의 NVIDIA TITAN RTX GPU를 가진다. 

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