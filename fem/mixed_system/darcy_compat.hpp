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

#ifndef MFEM_MIXED_SYSTEM_DARCY_COMPAT
#define MFEM_MIXED_SYSTEM_DARCY_COMPAT

// meq-integration ONLY. Jan's darcy-hdg-dev 9a1a61a265 renamed every Darcy*
// class to MixedSystem*, with no aliases. This header keeps the old type names
// compiling for the projects that build against this branch (meq, gffp) until
// they move their sources to the new names. It is not on any HDG branch and is
// never to be merged out of here.

#include "mixed_system_form.hpp"
#include "mixed_system_hybridization.hpp"
#include "mixed_system_reduction.hpp"
#ifdef MFEM_USE_MPI
#include "pmixed_system_form.hpp"
#endif

namespace mfem
{

using DarcyForm = MixedSystemForm;
using DarcyHybridization = MixedSystemHybridization;
using DarcyReduction = MixedSystemReduction;
using DarcyFluxReduction = MixedSystemFluxReduction;
using DarcyPotentialReduction = MixedSystemPotentialReduction;
using DarcyNPCOperator = MixedSystemNPCOperator;
using DarcyNPCSolver = MixedSystemNPCSolver;
using DarcyTangentDirection = MixedSystemTangentDirection;
using DarcyReconstructionOperator = MixedSystemReconstructionOperator;
using DarcyFluxLawTable = MixedSystemFluxLawTable;
using DarcyFluxLawSeam = MixedSystemFluxLawSeam;
#ifdef MFEM_USE_MPI
using ParDarcyForm = ParMixedSystemForm;
#endif

} // namespace mfem

#endif // MFEM_MIXED_SYSTEM_DARCY_COMPAT
