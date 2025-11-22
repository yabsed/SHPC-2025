#include <bits/stdc++.h>
#include <omp.h>
#include <unistd.h> 

int main() {

    int n = 10; 
    int arr[n]; 

    int without_reduction = 0; 
    int with_reduction = 0; 

    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i=0; i<n; i++){
            arr[i] = i; 
        }

        #pragma omp for reduction(+:with_reduction) nowait
        for (int i=0; i<n; i++){
            with_reduction += arr[i]; 
        }

        #pragma omp for nowait
        for (int i=0; i<n; i++){
            without_reduction += arr[i]; 
        }  
    }

    printf("%d %d\n", with_reduction, without_reduction); 
}