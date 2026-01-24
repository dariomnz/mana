#include <assert.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h> 
#include <unistd.h>

typedef struct {
    int id;
    double position;
} Particle;

int main(int argc, char **argv) {
    int max_iterations = 10000;
    if (argc > 1) max_iterations = atoi(argv[1]);

    int rank, comm_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    // Ahora permitimos que funcione con 1 o más procesos
    if (rank == 0) {
        printf("Comm. size = %d\n", comm_size);
        printf("Running test for %d iterations\n", max_iterations);
    }

    // --- Definición del Tipo Estructurado ---
    MPI_Datatype particle_type;
    int block_lengths[2] = {1, 1}; 
    MPI_Datatype types[2] = {MPI_INT, MPI_DOUBLE};
    MPI_Aint offsets[2];

    offsets[0] = offsetof(Particle, id);
    offsets[1] = offsetof(Particle, position);

    MPI_Type_create_struct(2, block_lengths, offsets, types, &particle_type);
    MPI_Type_commit(&particle_type);

    // --- Bucle de la prueba ---
    for (int i = 0; i < max_iterations; i++) {
        if (rank == 0 && i % 1000 == 999) {
            printf("Completed %d iterations\n", i + 1);
            fflush(stdout);
            sleep(1);
        }

        Particle send_p;
        Particle recv_p;

        send_p.id = i;
        send_p.position = (double)i * 1.5;

        // MPI_Sendrecv permite que el proceso se envíe datos a sí mismo 
        // sin bloquearse, o que funcione normalmente entre rank 0 y 1.
        int dest = (comm_size > 1) ? (rank + 1) % comm_size : rank;
        int source = (comm_size > 1) ? (rank - 1 + comm_size) % comm_size : rank;

        MPI_Sendrecv(&send_p, 1, particle_type, dest, 0,
                     &recv_p, 1, particle_type, source, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // Validación: lo que recibo debe coincidir con lo que envió el "vecino"
        // En caso de 1 solo proceso, source == dest == rank, así que recibo lo que yo envié.
        if (comm_size == 1) {
            assert(recv_p.id == i);
            assert(recv_p.position == (double)i * 1.5);
        }
    }

    if (rank == 0) printf("Test finished successfully.\n");

    MPI_Type_free(&particle_type);
    MPI_Finalize();
    return EXIT_SUCCESS;
}