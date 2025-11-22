#include <bits/stdc++.h>
#include <omp.h>
#include <unistd.h>

int i = -99; 

int main() {
    // 문제에서 제시된 두 개의 독립 루프를 OpenMP로 병렬 실행하는 예시 완성 코드
    int n = 100000;  // 루프 1 크기 (b)
    int m = 120000;  // 루프 2 크기 (y)

    std::vector<double> b(n, 0.0);
    std::vector<double> y(m, 0.0);

    // 두 루프는 서로 데이터 의존성이 없다고 가정

    #pragma omp parallel
    {
        #pragma omp for nowait
        for (i = 1; i < n; i++) {
            // 예시 계산: i를 이용한 수식 (메모리 접근 포함)
            b[i] = 0.25 * i + std::sqrt((double)i);
        }

        #pragma omp for nowait
        for (i = 0; i < m; i++) {
            // 예시 계산: 삼각함수 혼합 (계산량 확보)
            y[i] = std::sin(i * 0.001) + std::cos(i * 0.0005);
        }
    }

    printf("%d\n", i); // -99

    // 결과 검증을 위한 간단한 출력 (일부만)
    std::cout << "b[1] = " << b[1] << "  b[n-1] = " << b[n-1] << '\n';
    std::cout << "y[0] = " << y[0] << "  y[m-1] = " << y[m-1] << '\n';

    return 0;
}