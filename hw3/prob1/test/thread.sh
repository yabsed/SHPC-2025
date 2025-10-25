#!/bin/bash

# Run matrix multiply with varying thread counts and log Avg. time & throughput to CSV

CSV_FILE="results_threads.csv"

# Problem size and iterations (adjust if you want to run different sizes)
M=4096
N=4096
K=4096
ITER=4
VALIDATION="on"

# Write header if missing
if [ ! -f "$CSV_FILE" ]; then
    echo "datetime,M,N,K,threads,iterations,validation,avg_time_sec,avg_throughput_gflops,result" > "$CSV_FILE"
fi

for t in $(seq 8 8 256); do
    echo "Running: threads=$t iterations=$ITER M=$M N=$N K=$K"


    # Capture the run output so we can both show it and parse values
    output=$(srun --nodes=1 --exclusive numactl --physcpubind 0-31 ../main -v -t "$t" -n "$ITER" $M $N $K 2>&1)

    # Print the program output to console
    echo "$output"

    # Use RESULT variable and the simpler grep|awk parsing as requested
    RESULT="$output"

    # Parse Avg. time (seconds) using grep + awk (third token)
    avg_time=$(echo "$RESULT" | grep "Avg. time" | awk '{print $3}')

    # Parse Avg. throughput (GFLOPS) using grep + awk (third token)
    avg_throughput=$(echo "$RESULT" | grep "Avg. throughput" | awk '{print $3}')

    # Parse Result (e.g., VALID/INVALID) if present
    result=$(echo "$RESULT" | grep "Result:" | awk '{print $2}' | tr -d '\r')

    # Fallbacks if parsing failed
    [ -z "$avg_time" ] && avg_time=""
    [ -z "$avg_throughput" ] && avg_throughput=""
    [ -z "$result" ] && result=""

    # Timestamp in ISO format
    ts=$(date -Iseconds)


    # Append CSV row (fixed format to match number of fields)
    printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" "$ts" "$M" "$N" "$K" "$t" "$ITER" "$VALIDATION" "$avg_time" "$avg_throughput" "$result" >> "$CSV_FILE"

    echo "Logged to $CSV_FILE: threads=$t avg_time=$avg_time sec, avg_throughput=$avg_throughput GFLOPS"
    echo
done
