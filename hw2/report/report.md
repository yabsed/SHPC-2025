# HW2 : 2021-10585 설한동

## Theoretical Peak Performance of CPU

### (a) 실습 서버의 계산 노드에 장착된 CPU의 모델명

`lscpu` => `Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz`

### (b) 실습 서버의 계산 노드에 장착된 CPU의 개수 (socket 수)

`lscpu` => `Socket(s): 2`

### (c) base clock frequency와 boost clock frequency

- Base Clock : `lscpu` => `(...) Model name: Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz ` => 2.40GHz
- Boost Clock : `lscpu` =>  `(...) CPU max MHz: 3200.0000` => 3.20GHz

- 두 종류의 클럭이 있는 이유
    - 평상시에는 **Base Clock**으로 작동하며 전력 소비와 발열을 줄인다. 
    - 높은 성능이 필요할 때는 **Boost Clock**을 이용해 작업을 빠르게 처리한다. 
- Boost Clock 작동 조건
    - CPU의 상태가 안전 한계를 만족할 때 자동으로 작동한다. 
        - 프로세서 온도
        - 전력 소비량
        - 사용 중이 코어 갯수

### (d) CPU 하나의 physical 코어 개수와 logical 코어 개수

- `lscpu`
    - `Thread(s) per core: 1`
    - `Core(s) per socket: 10`

- Physical Core : `(Core(s) per socket)` = 10개
- Logical Core : `(Core(s) per socket) × (Thread(s) per core)` = 10개

- FP32 Theoretical Peak Performance 계산 <= **Physical Core**
    - 물리적인 하드웨어의 최대 성능을 측정해야 하므로
    - **실제 연산 유닛**의 갯수인 물리 코어 수를 기준으로 계산해야 한다. 

### (e) 코어당, 클럭당 AVX512 instruction 최대 연산량

1. Instruction 하나 당 연산 개수 : `32 operations/instruction`
    - 하나의 AVX-512 명령어는 `16개`의 FP32 데이터를 처리
        - AVX-512는 `512bit` 길이의 Vector Register를 사용
        - FP32는 `32bit`를 사용하는 부동소수점 데이터 타입
        - `16개 = 512bit / 32bit`
    - `16개 데이터 => 32회 연산`
        - **Fused Multiply-Add** 명렁어는 곱셈과 덧셈을 한번에 처리함
        - 하나의 FP32 데이터는 2개의 FLOPs 연산으로 처리
2. Clock Cylce당 Instruction 갯수: `2 instructions/cycle`
    - Intel의 Cascade Lake 아키텍처
    - => 코어 당 2개의 AVX-512 FMA 연산 유닛

```
(Instruction 하나 당 연산 개수) × (Clock Cycle 당 Instruction 개수)
 = 32 FP32 operations/instruction × 2 instructions/cycle
 = 64 FP32 operations/cycle
```


### (f) theoretical peak performance

```
(CPU 소켓 수)×(소켓 당 코어 수)×(Clock Frequency)×(코어 당, 사이클 당 연산 수)
 = (2개)×(10개)×(2.4GHz)×(64개) = 3072 GFLOPS
``` 