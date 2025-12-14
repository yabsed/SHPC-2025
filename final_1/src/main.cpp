#include <cuda_runtime.h>
#include <mpi.h>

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

static int num_samples = 1;
static bool run_validation = false;
static bool run_warmup = false;

MPI_Comm g_tp_comm = MPI_COMM_WORLD;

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
            " Usage: ./main  [-n 'num_samples'] [-v] [-w] [-h]\n");
    fprintf(stdout, " Options:\n");
    fprintf(stdout, "  -n: Number of input samples (default: 1)\n");
    fprintf(stdout, "  -v: Enable validation (default: OFF)\n");
    fprintf(stdout, "  -w: Enable warm-up (default: OFF)\n");
    fprintf(stdout, "  -h: Print manual and options (default: OFF)\n");
  }
}

void parse_args(int argc, char **argv) {
  int args;
  while ((args = getopt(argc, argv, "n:vwh")) != -1) {
    switch (args) {
      case 'n': num_samples = atoi(optarg); break;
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
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    
    // [GPU Setup] Assign GPU by *node-local rank* (not global rank)
    int local_rank = get_local_rank();
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        fprintf(stderr, "No CUDA devices found on rank %d\n", mpi_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CHECK_CUDA(cudaSetDevice(local_rank % device_count));

    int tp_rank = 0, tp_size = 1;
    MPI_Comm_rank(g_tp_comm, &tp_rank);
    MPI_Comm_size(g_tp_comm, &tp_size);

    int dev = -1;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    fprintf(stdout, "[rank %d/%d] local_rank=%d gpu=%d (%s) tp_rank=%d/%d\n",
            mpi_rank, mpi_size, local_rank, dev, prop.name, tp_rank, tp_size);
    fflush(stdout);

    parse_args(argc, argv);
    
    // Configuration
    std::string model_file = "/mnt/ramdisk/model.bin";
    std::string input_file = "data/inputs.bin";
    std::string output_file = "data/outputs.bin";
    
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

    double st = 0.0, et = 0.0;

    if (mpi_rank == 0) {
        fprintf(stdout, "Generating...");
        fflush(stdout);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) st = get_time();

    /* Call the main computation */
    // All ranks loop through all samples
    for (int sample_idx = 0; sample_idx < num_samples; sample_idx++) {
        // Get input for this sample
        std::vector<int> input_ids_vec(inputs_ptr + sample_idx * seq_length, 
                                      inputs_ptr + (sample_idx + 1) * seq_length);
        
        // Run forward pass (Cooperative TP)
        Tensor logits;
        model.forward(input_ids_vec, logits);
        
        // Copy results (Rank 0 only)
        if (mpi_rank == 0) {
            // logits is on GPU. Copy to Host pinned memory.
            // logits shape: (1, VOCAB_SIZE)
            CHECK_CUDA(cudaMemcpy(outputs_host + sample_idx * VOCAB_SIZE, 
                                  logits.data(), 
                                  VOCAB_SIZE * sizeof(float), 
                                  cudaMemcpyDeviceToHost));
        }
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        et = get_time();
        /* Print the result */
        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Elapsed time: %lf (sec)\n", et - st);
        fprintf(stdout, "Throughput: %lf (samples/sec)\n\n", 
                num_samples / (et - st));
    }

    ////////////////////////////////////////////////////////////////////
    // FINALIZATION                                                   //
    ////////////////////////////////////////////////////////////////////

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
    MPI_Finalize();
    return 0;
}