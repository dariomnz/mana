/*
  Test for the MPI_Type_create_subarray method

  Run with 2 ranks
  Defaults to 10000 iterations
  Intended to be run with mana_test.py

  Inspired by:
    Type_hvector_test.c
*/

#define _POSIX_C_SOURCE 199309L

#include <assert.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define BUFFER_SIZE 20
#define SUB_SIZE 5
#define START_OFFSET 4

int
main(int argc, char **argv)
{
  // Parse runtime argument
  int max_iterations = 10000; // default
  if (argc != 1) {
    max_iterations = atoi(argv[1]);
  }

  int rank, comm_size;

  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
  if (rank == 0) {
    printf("Comm. size = %d\n", comm_size);
    printf("Running test for %d iterations\n", max_iterations);
  }
  fflush(stdout);
  assert(comm_size == 2);

  MPI_Datatype subarray_type;
  int sizes[2] = {BUFFER_SIZE, BUFFER_SIZE};
  int subsizes[2] = {SUB_SIZE, SUB_SIZE};
  int starts[2] = {START_OFFSET, START_OFFSET};

  MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_INT,
                           &subarray_type);
  MPI_Type_commit(&subarray_type);

  int buffer[BUFFER_SIZE][BUFFER_SIZE];
  int recvbuf[SUB_SIZE * SUB_SIZE];

  for (int i = 0; i < max_iterations; i++) {
    if (i % 100 == 99) {
      printf("Completed %d iterations\n", i + 1);
      fflush(stdout);
        sleep(1);
    }

    // Initialize buffer with some pattern
    for (int j = 0; j < BUFFER_SIZE; j++) {
      for (int k = 0; k < BUFFER_SIZE; k++) {
        buffer[j][k] = j * BUFFER_SIZE + k + i;
      }
    }

    if (rank == 0) {
      int ret = MPI_Send(buffer, 1, subarray_type, 1, 0, MPI_COMM_WORLD);
      assert(ret == MPI_SUCCESS);
    } else {
      memset(recvbuf, 0, sizeof(recvbuf));
      int ret = MPI_Recv(recvbuf, SUB_SIZE * SUB_SIZE, MPI_INT, 0, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
      assert(ret == MPI_SUCCESS);
      for (int j = 0; j < SUB_SIZE; j++) {
        for (int k = 0; k < SUB_SIZE; k++) {
          int expected = (j + START_OFFSET) * BUFFER_SIZE + (k + START_OFFSET) + i;
          if (recvbuf[j * SUB_SIZE + k] != expected) {
            fprintf(stderr, "Iteration %d: Mismatch at subarray index [%d, %d]: expected %d, got %d\n",
                    i, j, k, expected, recvbuf[j * SUB_SIZE + k]);
            MPI_Abort(MPI_COMM_WORLD, 1);
          }
        }
      }
    }
  }

  MPI_Finalize();
  return EXIT_SUCCESS;
}
