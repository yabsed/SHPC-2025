#include <bits/stdc++.h>
#include <omp.h>

int main(){

    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num(); 
        printf("Hello from thread %d\n", tid);
    }
}