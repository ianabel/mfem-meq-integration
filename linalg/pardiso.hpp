// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#ifndef MFEM_PARDISO
#define MFEM_PARDISO

#include "../config/config.hpp"

#ifdef MFEM_USE_MKL_PARDISO

#include "mkl_pardiso.h"
#include "operator.hpp"
#include "sparsitypattern.hpp"

namespace mfem
{
/**
 * @brief MKL Parallel Direct Sparse Solver PARDISO
 *
 * Interface to MKL PARDISO: the direct sparse solver based on PARDISO
 */
class PardisoSolver : public mfem::Solver
{
public:
   enum MatType
   {
      REAL_STRUCTURE_SYMMETRIC = 1,
      REAL_SYMMETRIC_POSITIVE_DEFINITE = 2,
      REAL_SYMMETRIC_INDEFINITE = -2,
      REAL_NONSYMMETRIC = 11
   };

   /**
    * @brief Construct a new PardisoSolver object
    *
    */
   PardisoSolver();

   /**
    * @brief Set the Operator object and perform factorization
    *
    * @a op needs to be of type SparseMatrix.
    *
    * @param op Operator to use in factorization and solve
    */
   void SetOperator(const Operator &op) override;

   /**
    * @brief Solve
    *
    * @param b RHS vector
    * @param x Solution vector
    */
   void Mult(const Vector &b, Vector &x) const override;

   /**
    * @brief Solve for several right-hand sides in one pass
    *
    * The factors are walked once rather than once per column: PARDISO's
    * solve phase is called a single time with @a nrhs set to `X.Size()`,
    * which is one triangular sweep over the factors instead of `X.Size()`
    * of them. The arithmetic performed on any one column is unchanged, so
    * the saving is in memory traffic and call overhead, not in flops.
    *
    * `X.Size() == 1` forwards to Mult() and allocates nothing, following
    * STRUMPACKSolver::ArrayMult().
    *
    * @param X RHS vectors, all of length Width()
    * @param Y Solution vectors, all of length Height()
    */
   void ArrayMult(const Array<const Vector *> &X,
                  Array<Vector *> &Y) const override;

   /**
    * @brief Set the print level for MKL Pardiso
    *
    * Prints statistics after the factorization and after each solve.
    *
    * @param print_lvl Print level
    */
   void SetPrintLevel(int print_lvl);

   /**
    * @brief Set PARDISO's iterative refinement control: `iparm[7]` in MKL's
    * 0-based numbering. The constructor sets 2.
    *
    * The solve phase reads it, so it takes effect at the next Mult() without
    * refactorizing. As MKL documents it:
    * - a positive value is a cap: up to that many refinement steps on every
    *   solve, stopping early once the backward error is small enough;
    * - 0 refines, two steps, only after a numerical factorization that
    *   perturbed a pivot (see GetNumPerturbedPivots());
    * - a negative value is the cap with the residual accumulated in extended
    *   precision.
    *
    * Each step is a product with the matrix and another solve, so with
    * several right-hand sides it is paid once per column. With the default
    * of 2 it is paid even when no pivot was perturbed: one caller, factoring
    * an HDG trace system once and solving it for twenty right-hand sides,
    * saw two steps on every solve and none perturbed. MKL's level-1 report
    * put the additional calculations at 4.5 to 6 times the direct solve.
    * Whether a smaller cap keeps the accuracy a caller needs is the caller's
    * to check; GetNumRefinementSteps() says what was done.
    *
    * @param steps Value for `iparm[7]`
    */
   void SetMaxRefinementSteps(int steps) { iparm[7] = steps; }

   /**
    * @brief The number of iterative refinement steps the last solve phase
    * performed (`iparm[6]`, an MKL output). 0 before the first solve.
    */
   int GetNumRefinementSteps() const { return iparm[6]; }

   /**
    * @brief The number of pivots the last numerical factorization perturbed
    * (`iparm[13]`, an MKL output). 0 before the first factorization.
    *
    * Pivots below `10^-iparm[9]` relative are perturbed rather than taken.
    * The constructor sets `iparm[9]` to 13.
    */
   int GetNumPerturbedPivots() const { return iparm[13]; }

   /**
    * @brief Set `iparm[index]`, in MKL's 0-based numbering, for the phases
    * that follow.
    *
    * Every call into PARDISO passes the whole array, so a value takes effect
    * at the next phase that reads it. SetOperator() runs the analysis and the
    * numerical factorization, Mult() the solve. **Anything the analysis reads
    * must be set before SetOperator()**: the reordering `iparm[1]`, the
    * reproducibility control `iparm[33]` (see SetReproducible()), and so on.
    * A value the analysis reads that is set afterwards is silently ignored
    * until the next SetOperator().
    *
    * Four entries belong to this class and are refused:
    * - `iparm[0]` (1: the rest of the array is used at all);
    * - `iparm[5]` (0: Mult() writes x and leaves b untouched);
    * - `iparm[27]` (the precision, which is that of real_t);
    * - `iparm[34]` (1: SetOperator() passes 0-based CSR arrays).
    *
    * The constructor's other settings are in pardiso.cpp. Some outputs are
    * reported only on request: MKL fills `iparm[17]` (nonzeros in the
    * factors) and `iparm[18]` (MFLOPS of the factorization) only when they
    * are negative on entry, so SetIparm(17, -1) before SetOperator() asks
    * for the first.
    */
   void SetIparm(int index, int value)
   {
      MFEM_VERIFY(index >= 0 && index < 64,
                  "PardisoSolver: iparm index " << index << " is out of range");
      MFEM_VERIFY(index != 0 && index != 5 && index != 27 && index != 34,
                  "PardisoSolver: iparm[" << index << "] is set by the class "
                  "and must not change");
      MFEM_VERIFY(!(index == 1 && value == 3 && iparm[33] > 0) &&
                  !(index == 33 && value > 0 && iparm[1] == 3),
                  "PardisoSolver: MKL's parallel reordering (iparm[1] = 3) "
                  "prevents the reproducible mode (iparm[33] > 0)");
      iparm[index] = value;
   }

   /**
    * @brief `iparm[index]`, in MKL's 0-based numbering: an input as set, or
    * an output as the last phase reported it.
    *
    * After SetOperator(): `iparm[14]`, `iparm[15]`, `iparm[16]` (peak memory
    * of the analysis, permanent memory of the analysis, memory of the
    * factorization, kB), `iparm[17]` and `iparm[18]` if requested (see
    * SetIparm()), `iparm[13]` (perturbed pivots), `iparm[21]`, `iparm[22]`
    * (inertia, symmetric indefinite only), `iparm[62]` (out-of-core memory).
    * After Mult(): `iparm[6]` (refinement steps).
    */
   int GetIparm(int index) const
   {
      MFEM_VERIFY(index >= 0 && index < 64,
                  "PardisoSolver: iparm index " << index << " is out of range");
      return iparm[index];
   }

   /**
    * @brief Make the factorization and the solve give the same bits at any
    * number of threads: MKL's conditional numerical reproducibility,
    * `iparm[33] = threads`. 0, the constructor's setting, turns it off.
    * Call before SetOperator(), which is where the analysis reads it.
    *
    * What it guarantees was measured (oneMKL 2026.2, 16 hardware threads, a
    * nonsymmetric 9-point matrix of 160,000 rows, this class's other
    * settings, double and single):
    * - With `threads` = N > 0 the solution was bitwise identical whatever
    *   number of threads PARDISO was given, 1 to 16, MORE than N included,
    *   at each of N = 1, 4, 8, 16, and run to run. With 0 it differed between
    *   every pair of thread counts, and between two runs at 8 threads.
    * - **The answer depends on N.** Each N gave different bits. N is a
    *   constant to hold fixed across every run that is to be compared, not
    *   the thread count of the current run. MKL's guidance is to set it to
    *   the number of threads actually available, since a larger N can cost
    *   performance.
    * - Neither mkl_cbwr_set() nor `MKL_CBWR` was needed, and this class does
    *   not call mkl_cbwr_set(): the branch it sets is process-wide and MKL
    *   requires it before any other MKL call. A CNR branch set by the caller
    *   with N = 0 made 1 to 8 threads agree on that machine too (with the
    *   automatic N, which there was 8), but which N MKL picks is the
    *   machine's; a fixed N is the portable route.
    * - A value set after SetOperator() reproduced nothing (the bits moved
    *   with the thread count) until the next SetOperator().
    * - Cost there: the factorization unchanged, the solve phase about 3x
    *   (0.05 s to 0.16 s at 8 threads, with two refinement steps).
    *
    * Measured by a downstream application on the same oneMKL, with N = 8 (a
    * nonlinear solve whose whole output file came out bitwise identical at
    * 1, 4 and 8 threads, double and single):
    * - **A solve of several right-hand sides in one call (`nrhs` > 1) is NOT
    *   reproducible.** It differed between thread counts with matrix types 1
    *   and 11, double and single, N = 4 and 8, `iparm[24]` 0, 1 and 2,
    *   `iparm[23]` 1 and 10, and every `MKL_CBWR` branch. The same columns
    *   solved one at a time were identical. Solve column by column in this
    *   mode.
    * - **The solve phase does not scale with threads in this mode.** One
    *   column took 1.03 to 1.05 s at 1, 2, 4 and 8 threads alike, against
    *   0.48 s at one thread and 0.19 s at eight with the mode off; the
    *   factorization was unchanged.
    *
    * MKL's parallel reordering (`iparm[1]` = 3) prevents this mode, and the
    * combination is refused. The constructor's reordering is METIS (2).
    *
    * @param threads Value for `iparm[33]`: 0 (off) or N > 0
    */
   void SetReproducible(int threads)
   {
      MFEM_VERIFY(threads >= 0, "PardisoSolver: SetReproducible(" << threads
                  << "): 0 turns it off, N > 0 fixes the answer");
      SetIparm(33, threads);
   }

   /**
    * @brief Set the matrix type
    *
    * The matrix type supported is either real and symmetric or real and
    * non-symmetric.
    *
    * @param mat_type Matrix type
    */
   void SetMatrixType(MatType mat_type);

   /**
    * @brief Retain the analysis phase across SetOperator() calls and reuse it
    * whenever the sparsity pattern is unchanged. Off by default.
    *
    * PARDISO's phase 11, the reordering and symbolic factorization, depends
    * only on the sparsity pattern. A caller that refactorizes a matrix whose
    * pattern does not change -- a Newton iteration, an implicit time step, a
    * continuation loop, a parameter sweep -- otherwise repeats it on every
    * SetOperator() call and uses it once. With reuse, such a call is phase 22
    * alone.
    *
    * The pattern is checked, not assumed, by the exact comparison described in
    * UMFPackSolver::SetReuseSymbolic(): when it has changed, the factorization
    * is released and phase 11 is run again.
    *
    * @param reuse Whether to reuse the analysis
    */
   void SetReuseSymbolic(bool reuse = true);

   /// Whether analysis reuse is enabled; see SetReuseSymbolic().
   bool GetReuseSymbolic() const { return reuse_symbolic; }

   /**
    * @brief The number of analyses actually performed, that is, of PARDISO
    * phase 11 calls. Without reuse this is the number of SetOperator() calls;
    * with reuse it is the number of times the pattern changed.
    */
   long GetNumSymbolicFactorizations() const { return num_symbolic; }

   /**
    * @brief The number of numeric factorizations actually performed, that is,
    * of PARDISO phase 22 calls. Reuse never skips one of these.
    */
   long GetNumNumericFactorizations() const { return num_numeric; }

   ~PardisoSolver();

private:
   // Global number of rows
   int m;

   // Number of nonzero entries
   int nnz;

   // CSR data structure for the copy data of the local CSR matrix
   int *csr_rowptr = nullptr;
   real_t *reordered_csr_nzval = nullptr;
   int *reordered_csr_colind = nullptr;

   // Internal solver memory pointer pt,
   // 32-bit: int pt[64]
   // 64-bit: long int pt[64] or void *pt[64] should be OK on both architectures
   mutable void *pt[64] = {0};

   // Solver control parameters, detailed description can be found in the
   // constructor.
   mutable int iparm[64] = {0};
   mutable int maxfct, mnum, msglvl, phase, error;
   int mtype;
   // Number of right-hand sides of the next solve phase. Mutable because
   // ArrayMult() is const and sets it from the number of columns it is
   // given; CuDSSSolver does the same. PARDISO reads it only in the solve
   // phase, so changing it after the factorization is legal.
   mutable int nrhs;

   // Column-major packing of the right-hand sides and the solutions, sized
   // nrhs*m and reused across calls, as in STRUMPACKSolver. Empty until a
   // multi-column ArrayMult() asks for them.
   mutable Vector rhs_buf, sol_buf;

   // Dummy variables
   mutable int idum;
   mutable real_t ddum;

   // Whether the analysis may be retained and reused; see SetReuseSymbolic()
   bool reuse_symbolic = false;

   // The pattern the retained analysis was made for; empty unless reusing
   RetainedSparsityPattern pattern;

   // Whether pt holds a factorization, and so has memory to release
   bool factored = false;

   // The number of phase 11 and phase 22 calls actually made
   long num_symbolic = 0;
   long num_numeric = 0;

   // Release the memory held by pt, if there is any
   void ReleaseFactorization();
};
} // namespace mfem

#endif // MFEM_USE_MKL_PARDISO

#endif
