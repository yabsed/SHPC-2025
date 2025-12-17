#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h> // [OpenMP] 헤더 추가

#include "model.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <unistd.h>

extern MPI_Comm g_tp_comm;
extern MPI_Comm g_pp_comm;

static int num_samples = 1;
static int micro_batch_size = 0; // 0 means auto (equal to num_samples)
static bool run_validation = false;
static bool run_warmup = false;

MPI_Comm g_tp_comm = MPI_COMM_WORLD;
MPI_Comm g_pp_comm = MPI_COMM_WORLD;

double get_time() {
  struct timespec tv;
  clock_gettime(CLOCK_MONOTONIC, &tv);

  return tv.tv_sec + tv.tv_nsec * 1e-9;
}

static int get_local_rank() {
    const char* env_vars[] = {
            "OMPI_COMM_WORLD_LOCAL_RANK",  // OpenMPI
            "MV2_COMM_WORLD_LOCAL_RANK",   // MVAPICH2
            "SLURM_LOCALID",               // Slurm
            "PMI_LOCAL_RANK"               // PMI
    };

    for (const char* var : env_vars) {
        const char* val = std::getenv(var);
        if (val && *val) return std::atoi(val);
    }

    int local_rank = 0;
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);
    return local_rank;
}

// Helper function to read int32 from file
int32_t read_int32(std::ifstream& file) {
    int32_t value;
    file.read(reinterpret_cast<char*>(&value), sizeof(int32_t));
    return value;
}

// Helper function to read float from file
float read_float(std::ifstream& file) {
    float value;
    file.read(reinterpret_cast<char*>(&value), sizeof(float));
    return value;
}

// Helper function to write int32 to file
void write_int32(std::ofstream& file, int32_t value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(int32_t));
}

// Helper function to write float to file
void write_float(std::ofstream& file, float value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(float));
}

void print_help() {
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout,
            " Usage: ./main  [-n 'num_samples'] [-m 'micro_batch_size'] [-v] [-w] [-h]\n");
    fprintf(stdout, " Options:\n");
    fprintf(stdout, "  -n: Number of input samples (default: 1)\n");
    fprintf(stdout, "  -m: Micro-batch size (default: 0 [auto])\n");
    fprintf(stdout, "  -v: Enable validation (default: OFF)\n");
    fprintf(stdout, "  -w: Enable warm-up (default: OFF)\n");
    fprintf(stdout, "  -h: Print manual and options (default: OFF)\n");
  }
}

void parse_args(int argc, char **argv) {
  int args;
  while ((args = getopt(argc, argv, "n:m:vwh")) != -1) {
    switch (args) {
      case 'n': num_samples = atoi(optarg); break;
      case 'm': micro_batch_size = atoi(optarg); break;
      case 'v': run_validation = true; break;
      case 'w': run_warmup = true; break;
      case 'h':
        print_help();
        exit(0);
        break;
      default:
        print_help();
        exit(0);
        break;
    }
  }

    if (num_samples <= 0) {
        int mpi_rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        if (mpi_rank == 0) {
            fprintf(stderr, "ERROR: -n must be >= 1 (got %d)\n", num_samples);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
  
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout, "\n=============================================\n");
    fprintf(stdout, " Model: LFM2-8B-A1B\n");
    fprintf(stdout, "---------------------------------------------\n");
    fprintf(stdout, " Validation: %s\n", run_validation ? "ON" : "OFF");
    fprintf(stdout, " Warm-up: %s\n", run_warmup ? "ON" : "OFF");
    fprintf(stdout, " Number of samples: %d\n", num_samples);
    fprintf(stdout, "=============================================\n\n");
  }
}

int main(int argc, char* argv[]) {
    int mpi_rank, mpi_size;
    
    // [OpenMP] MPI 초기화를 Thread-Safe 모드로 변경
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided < MPI_THREAD_MULTIPLE) {
        // 일부 MPI 구현체는 MULTIPLE을 지원하지 않을 수 있음. 경고 출력.
        // 하지만 -fopenmp가 있다면 보통 동작함.
        int r; MPI_Comm_rank(MPI_COMM_WORLD, &r);
        if (r == 0) fprintf(stderr, "Warning: MPI_THREAD_MULTIPLE not supported, falling back to %d\n", provided);
    }

    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    // Build per-node communicator (used as tensor-parallel communicator)
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, mpi_rank, MPI_INFO_NULL, &node_comm);
    int node_rank = 0, node_size = 1;
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_size);

    // Leaders communicator: one rank per node (node_rank==0)
    MPI_Comm leaders_comm = MPI_COMM_NULL;
    if (node_rank == 0) {
        MPI_Comm_split(MPI_COMM_WORLD, 0, mpi_rank, &leaders_comm);
    } else {
        MPI_Comm_split(MPI_COMM_WORLD, MPI_UNDEFINED, mpi_rank, &leaders_comm);
    }

    int node_id = 0;
    int num_nodes = 1;
    if (node_rank == 0) {
        MPI_Comm_rank(leaders_comm, &node_id);
        MPI_Comm_size(leaders_comm, &num_nodes);
    }
    // Broadcast node_id/num_nodes to all ranks on the same node
    MPI_Bcast(&node_id, 1, MPI_INT, 0, node_comm);
    MPI_Bcast(&num_nodes, 1, MPI_INT, 0, node_comm);

    // Pipeline parallelism runs across ranks on the same node.
    g_pp_comm = node_comm;

    // Disable tensor-parallel slicing/allreduce: each pipeline stage is a single rank.
    // This keeps existing TP code paths safe (world_size==1 => no-op allreduce, no slicing).
    g_tp_comm = MPI_COMM_SELF;
    
    // [GPU Setup] Assign GPU by *node-local rank* (not global rank)
    int local_rank = get_local_rank();
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        fprintf(stderr, "No CUDA devices found on rank %d\n", mpi_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CHECK_CUDA(cudaSetDevice(local_rank % device_count));

    int pp_rank = 0, pp_size = 1;
    MPI_Comm_rank(g_pp_comm, &pp_rank);
    MPI_Comm_size(g_pp_comm, &pp_size);

    int dev = -1;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
        fprintf(stdout, "[rank %d/%d] node=%d/%d node_rank=%d/%d local_rank=%d gpu=%d (%s) pp_rank=%d/%d\n",
            mpi_rank, mpi_size, node_id, num_nodes, node_rank, node_size,
            local_rank, dev, prop.name, pp_rank, pp_size);
    fflush(stdout);

    parse_args(argc, argv);

    // Select parallelism mode.
    // - Validation (-v): keep original tensor-parallel math (matches reference).
    // - Normal run: use pipeline-parallel (layer-parallel) without TP collectives.
    g_tp_comm = run_validation ? node_comm : MPI_COMM_SELF;
    
    // Configuration
    std::string model_file = "/mnt/ramdisk/model.bin";
    std::string input_file = "data/inputs.bin";
    std::string output_file = "data/outputs.bin";
    
    // Auto-configure micro-batch size if not set
    if (micro_batch_size <= 0) {
        micro_batch_size = num_samples;
    }
    
    ////////////////////////////////////////////////////////////////////
    // INITIALIZATION                                                 //
    ////////////////////////////////////////////////////////////////////

    // Host buffers (only allocated on Rank 0 for I/O)
    int *inputs_host = nullptr;
    float *outputs_host = nullptr;
    
    int32_t total_samples = 0;
    int32_t seq_length = 0;

    if (mpi_rank == 0) fprintf(stdout, "Initializing inputs and outputs...");
    
    // 1. Read Inputs (Rank 0 only)
    if (mpi_rank == 0) {
        std::ifstream infile(input_file, std::ios::binary);
        if (!infile) {
            fprintf(stderr, "Failed to open input file: %s\n", input_file.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        total_samples = read_int32(infile);
        seq_length = read_int32(infile);

        if (total_samples <= 0 || seq_length <= 0) {
            fprintf(stderr, "Invalid input file header: total_samples=%d seq_length=%d\n",
                    total_samples, seq_length);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (num_samples > total_samples) {
            fprintf(stderr,
                    "WARNING: requested num_samples=%d > total_samples=%d; clamping to %d\n",
                    num_samples, total_samples, total_samples);
            num_samples = total_samples;
        }

        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Input file info:\n");
        fprintf(stdout, "  Total samples: %d\n", total_samples);
        fprintf(stdout, "  Sequence length: %d\n", seq_length);
        fprintf(stdout, "  Processing samples: %d\n", num_samples);
        fprintf(stdout, "\n");

        CHECK_CUDA(cudaMallocHost(&inputs_host, num_samples * seq_length * sizeof(int)));

        for (int i = 0; i < num_samples; i++) {
            std::vector<int32_t> temp_input(seq_length);
            infile.read(reinterpret_cast<char*>(temp_input.data()), seq_length * sizeof(int32_t));
            if (!infile) {
                fprintf(stderr, "Failed to read sample %d (seq_length=%d) from %s\n",
                        i, seq_length, input_file.c_str());
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            for (int j = 0; j < seq_length; j++) {
                inputs_host[i * seq_length + j] = static_cast<int>(temp_input[j]);
            }
        }
        infile.close();

        CHECK_CUDA(cudaMallocHost(&outputs_host, num_samples * VOCAB_SIZE * sizeof(float)));
    }
    
    // 2. Broadcast Input Metadata
    MPI_Bcast(&seq_length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&num_samples, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    // 3. Broadcast Input Data (To all ranks)
    // All ranks need the full input to replicate processing or slice if needed.
    // In our TP design, input is replicated.
    std::vector<int> inputs_buffer;
    if (mpi_rank != 0) {
        inputs_buffer.resize(num_samples * seq_length);
    }
    
    int* inputs_ptr = (mpi_rank == 0) ? inputs_host : inputs_buffer.data();
    MPI_Bcast(inputs_ptr, num_samples * seq_length, MPI_INT, 0, MPI_COMM_WORLD);

    // Load model (Each rank loads its slice)
    if (mpi_rank == 0) fprintf(stdout, "Loading model from %s...", model_file.c_str());
    
    // Ensure all ranks are ready to load
    MPI_Barrier(MPI_COMM_WORLD);
    LFM2Model model(model_file);

    /* Warm-up */
    if (run_warmup) {
        if (mpi_rank == 0) fprintf(stdout, "Warming up...");
        std::vector<int> warmup_input(inputs_ptr, inputs_ptr + seq_length);
        Tensor warmup_logits;
        // All ranks participate in forward
        for (int i = 0; i < 3; i++) {
            model.forward(warmup_input, warmup_logits);
        }
        if (mpi_rank == 0) fprintf(stdout, "Done!\n\n");
    }

    ////////////////////////////////////////////////////////////////////
    // MODEL COMPUTATION                                              //
    ////////////////////////////////////////////////////////////////////

    // Distribute samples across nodes (data-parallel across nodes, TP within node)
    const int sample_begin = (int)((int64_t)num_samples * node_id / num_nodes);
    const int sample_end = (int)((int64_t)num_samples * (node_id + 1) / num_nodes);
    const int local_num_samples = sample_end - sample_begin;

    float* local_outputs_host = nullptr;
    if (node_rank == 0) {
        if (node_id == 0) {
            // Root node writes directly into the final output buffer
            local_outputs_host = outputs_host + (size_t)sample_begin * VOCAB_SIZE;
        } else if (local_num_samples > 0) {
            CHECK_CUDA(cudaMallocHost(&local_outputs_host, (size_t)local_num_samples * VOCAB_SIZE * sizeof(float)));
        }
    }

    if (mpi_rank == 0) {
        fprintf(stdout, "Generating...\n");
        fprintf(stdout, "Data-parallel across nodes: num_nodes=%d, samples=%d\n", num_nodes, num_samples);
        fprintf(stdout, "- node %d handles samples [%d, %d) (%d samples)\n",
                node_id, sample_begin, sample_end, local_num_samples);
        fflush(stdout);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    double local_st = 0.0;
    if (node_rank == 0) local_st = get_time();

    /* Call the main computation */
    // All ranks on the same node cooperate (TP) on the samples assigned to that node.
    // Use a single batched forward to exploit num_samples >> 1.
    if (local_num_samples > 0) {
        // Register inputs_buffer for async copy if needed
        if (mpi_rank != 0) {
            cudaHostRegister(inputs_buffer.data(), inputs_buffer.size() * sizeof(int), cudaHostRegisterDefault);
        }

        const bool use_pipeline_parallel = (pp_size > 1);

        // Create streams
        // NOTE: In pipeline-parallel mode we must keep a consistent microbatch order across ranks.
        // Using OpenMP dynamic scheduling + multiple in-flight microbatches can reorder blocking MPI
        // Send/Recv of large activations and corrupt outputs.
        const int n_streams = use_pipeline_parallel ? 1 : 2;
        cudaStream_t streams[n_streams];
        for (int i = 0; i < n_streams; i++) CHECK_CUDA(cudaStreamCreate(&streams[i]));

        // Allocate device memory for inputs
        int* d_input_ids = nullptr;
        size_t total_ids_count = (size_t)local_num_samples * (size_t)seq_length;
        CHECK_CUDA(cudaMalloc(&d_input_ids, total_ids_count * sizeof(int)));

        // Output tensors for each stream to allow memory reuse and safety
        std::vector<Tensor> stream_logits(n_streams);

        if (use_pipeline_parallel) {
            for (int i = 0; i < local_num_samples; i += micro_batch_size) {
                const int stream_idx = 0;
                int current_batch = std::min(micro_batch_size, local_num_samples - i);
                size_t current_offset = (size_t)i * (size_t)seq_length;
                size_t current_size = (size_t)current_batch * (size_t)seq_length;

                CHECK_CUDA(cudaMemcpyAsync(d_input_ids + current_offset,
                                          inputs_ptr + (size_t)sample_begin * (size_t)seq_length + current_offset,
                                          current_size * sizeof(int),
                                          cudaMemcpyHostToDevice,
                                          streams[stream_idx]));

                model.forward_batch(d_input_ids + current_offset,
                                   (size_t)current_batch,
                                   (size_t)seq_length,
                                   stream_logits[stream_idx],
                                   streams[stream_idx]);

                if (node_rank == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(local_outputs_host + (size_t)i * VOCAB_SIZE,
                                              stream_logits[stream_idx].data(),
                                              (size_t)current_batch * (size_t)VOCAB_SIZE * sizeof(float),
                                              cudaMemcpyDeviceToHost,
                                              streams[stream_idx]));
                }
            }
        } else {
            // [OpenMP] Multi-threaded Pipeline Loop
            // CPU가 AllReduce 등 동기화로 멈추는 동안 다른 스레드가 다음 배치를 실행할 수 있게 함.
            omp_set_num_threads(n_streams);

            #pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < local_num_samples; i += micro_batch_size) {
                // [OpenMP] 스레드 번호를 통해 고유한 스트림 사용 (0 또는 1)
                int stream_idx = omp_get_thread_num();

                int current_batch = std::min(micro_batch_size, local_num_samples - i);
                size_t current_offset = (size_t)i * (size_t)seq_length;
                size_t current_size = (size_t)current_batch * (size_t)seq_length;

                // 1. H2D Copy (Async)
                CHECK_CUDA(cudaMemcpyAsync(d_input_ids + current_offset,
                                          inputs_ptr + (size_t)sample_begin * (size_t)seq_length + current_offset,
                                          current_size * sizeof(int),
                                          cudaMemcpyHostToDevice,
                                          streams[stream_idx]));

                // 2. Compute (Async)
                model.forward_batch(d_input_ids + current_offset,
                                   (size_t)current_batch,
                                   (size_t)seq_length,
                                   stream_logits[stream_idx],
                                   streams[stream_idx]);

                // 3. D2H Copy (Async)
                if (node_rank == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(local_outputs_host + (size_t)i * VOCAB_SIZE,
                                              stream_logits[stream_idx].data(),
                                              (size_t)current_batch * (size_t)VOCAB_SIZE * sizeof(float),
                                              cudaMemcpyDeviceToHost,
                                              streams[stream_idx]));
                }
            }
        }

        // Synchronize and cleanup
        for (int i = 0; i < n_streams; i++) {
            CHECK_CUDA(cudaStreamSynchronize(streams[i]));
            CHECK_CUDA(cudaStreamDestroy(streams[i]));
        }
        
        CHECK_CUDA(cudaFree(d_input_ids));
        
        if (mpi_rank != 0) {
            cudaHostUnregister(inputs_buffer.data());
        }
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    // Gather outputs from node leaders to global rank 0
    if (node_rank == 0) {
        std::vector<int> recv_counts;
        std::vector<int> recv_displs;
        if (node_id == 0) {
            recv_counts.resize(num_nodes);
            recv_displs.resize(num_nodes);
            for (int nid = 0; nid < num_nodes; nid++) {
                int b = (int)((int64_t)num_samples * nid / num_nodes);
                int e = (int)((int64_t)num_samples * (nid + 1) / num_nodes);
                recv_counts[nid] = (e - b) * VOCAB_SIZE;
                recv_displs[nid] = b * VOCAB_SIZE;
            }
        }

        int sendcount = local_num_samples * VOCAB_SIZE;
        void* sendbuf = (node_id == 0) ? MPI_IN_PLACE : (void*)local_outputs_host;
        float* recvbuf = (node_id == 0) ? outputs_host : nullptr;

        MPI_Gatherv(sendbuf, sendcount, MPI_FLOAT,
                    recvbuf,
                    node_id == 0 ? recv_counts.data() : nullptr,
                    node_id == 0 ? recv_displs.data() : nullptr,
                    MPI_FLOAT, 0, leaders_comm);
    }

    // Timing: take the max leader time (critical path)
    double local_et = 0.0;
    double local_elapsed = 0.0;
    if (node_rank == 0) {
        local_et = get_time();
        local_elapsed = local_et - local_st;
    }
    double max_elapsed = 0.0;
    if (node_rank == 0) {
        MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, leaders_comm);
    }

    if (mpi_rank == 0) {
        /* Print the result */
        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Elapsed time (max over nodes): %lf (sec)\n", max_elapsed);
        fprintf(stdout, "Throughput: %lf (samples/sec)\n\n",
                num_samples / max_elapsed);
    }

    ////////////////////////////////////////////////////////////////////
    // FINALIZATION                                                   //
    ////////////////////////////////////////////////////////////////////

    if (node_rank == 0 && node_id != 0 && local_outputs_host != nullptr) {
        CHECK_CUDA(cudaFreeHost(local_outputs_host));
    }

    if (mpi_rank == 0) {
        /* Save outputs */
        fprintf(stdout, "Saving outputs to %s...", output_file.c_str());
        std::ofstream outfile(output_file, std::ios::binary);
        write_int32(outfile, num_samples);
        write_int32(outfile, VOCAB_SIZE);
        outfile.write(reinterpret_cast<const char*>(outputs_host), num_samples * VOCAB_SIZE * sizeof(float));
        outfile.close();
        fprintf(stdout, "Done!\n");

        if (run_validation) {
            std::string answer_file = "data/answers.bin";
            std::ifstream ansfile(answer_file, std::ios::binary);

            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << "Validating against reference answers..." << std::endl;
            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << std::endl;
        
            // Read answer file header
            int32_t ans_num_samples = read_int32(ansfile);
            int32_t ans_vocab_size = read_int32(ansfile);
        
            // Reopen outputs.bin to read for comparison
            std::ifstream outfile_read(output_file, std::ios::binary);
            int32_t out_num_samples = read_int32(outfile_read);
            (void)read_int32(outfile_read); // out_vocab_size - not used
        
            int num_compare = std::min(num_samples, std::min(ans_num_samples, out_num_samples));
            std::cout << "Comparing " << num_compare << " samples..." << std::endl;
            std::cout << "Threshold: 1e-3" << std::endl;
        
            const float THRESHOLD = 1e-3f;
            int total_values = 0;
            int mismatches = 0;

            int top1_matches = 0;
            int first_mismatch_idx = -1;
            float first_mismatch_output = 0.0f;
            float first_mismatch_answer = 0.0f;
            
            for (int sample_idx = 0; sample_idx < num_compare; sample_idx++) {
                std::vector<float> output_logits(VOCAB_SIZE);
                std::vector<float> answer_logits(VOCAB_SIZE);
                
                // Read logits from both files
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    output_logits[i] = read_float(outfile_read);
                }
                
                for (int32_t i = 0; i < ans_vocab_size; i++) {
                    if (i < static_cast<int32_t>(VOCAB_SIZE)) {
                        answer_logits[i] = read_float(ansfile);
                    } else {
                        read_float(ansfile); // Skip extra values
                    }
                }
                
                // Compare values
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    float diff = std::abs(output_logits[i] - answer_logits[i]);
                    total_values++;
                    
                    if (diff > THRESHOLD) {
                        if (first_mismatch_idx == -1) {
                            first_mismatch_idx = sample_idx * VOCAB_SIZE + i;
                            first_mismatch_output = output_logits[i];
                            first_mismatch_answer = answer_logits[i];
                        }
                        mismatches++;
                    }
                }
                
                // Check top-1 prediction
                int top1_output = std::max_element(output_logits.begin(), output_logits.end()) - output_logits.begin();
                int top1_answer = std::max_element(answer_logits.begin(), answer_logits.end()) - answer_logits.begin();
                
                if (top1_output == top1_answer) {
                    top1_matches++;
                }
            }
            
            outfile_read.close();
            ansfile.close();
            
            std::cout << std::endl;
            
            // Print top-1 accuracy
            float top1_accuracy = (float)top1_matches / num_compare * 100.0f;
            std::cout << "Top-1 Prediction Accuracy: " << top1_accuracy << "% " 
                      << "(" << top1_matches << "/" << num_compare << ")" << std::endl;
            
            // Final verdict
            if (mismatches == 0) {
                fprintf(stdout, "VALID\n");
            } else {
                fprintf(stdout, "INVALID\n");
                if (first_mismatch_idx != -1) {
                    int sample_num = first_mismatch_idx / VOCAB_SIZE;
                    int vocab_idx = first_mismatch_idx % VOCAB_SIZE;
                    fprintf(stdout, "First mismatch at sample[%d], vocab[%d] "
                            "(output[%d]=%.6f <-> answer[%d]=%.6f)\n",
                            sample_num, vocab_idx, first_mismatch_idx, first_mismatch_output,
                            first_mismatch_idx, first_mismatch_answer);
                }
                fprintf(stdout, "Total mismatches: %d/%d\n", mismatches, total_values);
            }
        }

        // Free pinned memory
        CHECK_CUDA(cudaFreeHost(inputs_host));
        CHECK_CUDA(cudaFreeHost(outputs_host));
    }

    /* MPI Finalization */
    if (leaders_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&leaders_comm);
    }
    // NOTE: node_comm is intentionally not freed here because g_tp_comm points to it
    // and other objects may still reference g_tp_comm before MPI_Finalize.
    MPI_Finalize();
    return 0;
}