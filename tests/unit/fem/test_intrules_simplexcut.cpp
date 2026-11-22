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

#include "mfem.hpp"
#include "unit_tests.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <vector>

using namespace mfem;

namespace simplex_cut
{

/// The level set phi on the reference triangle as dofs of a nodal triangle
/// (exact for a polynomial of its degree).
Vector Dofs(const FiniteElement &fe,
            std::function<real_t(real_t, real_t)> phi)
{
   const IntegrationRule &nodes = fe.GetNodes();
   Vector dofs(nodes.GetNPoints());
   for (int i = 0; i < nodes.GetNPoints(); i++)
   {
      dofs(i) = phi(nodes.IntPoint(i).x, nodes.IntPoint(i).y);
   }
   return dofs;
}

/// Integral of x^a y^b over a rule.
real_t Moment(const IntegrationRule &ir, int a, int b)
{
   real_t s = 0.0;
   for (int i = 0; i < ir.GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir.IntPoint(i);
      s += ip.weight * std::pow(ip.x, a) * std::pow(ip.y, b);
   }
   return s;
}

/// Integral of x^a y^b over a straight triangle, exactly.
real_t TriMoment(const real_t X[3], const real_t Y[3], int a, int b)
{
   const IntegrationRule &ir = IntRules.Get(Geometry::TRIANGLE, a + b + 2);
   const real_t det = std::abs((X[1] - X[0]) * (Y[2] - Y[0])
                               - (X[2] - X[0]) * (Y[1] - Y[0]));
   real_t s = 0.0;
   for (int q = 0; q < ir.GetNPoints(); q++)
   {
      const IntegrationPoint &r = ir.IntPoint(q);
      const real_t x = X[0] + r.x * (X[1] - X[0]) + r.y * (X[2] - X[0]);
      const real_t y = Y[0] + r.x * (Y[1] - Y[0]) + r.y * (Y[2] - Y[0]);
      s += r.weight * det * std::pow(x, a) * std::pow(y, b);
   }
   return s;
}

/// Sum of a rule's weights.
real_t Weight(const IntegrationRule &ir) { return Moment(ir, 0, 0); }

/** The area and the arc length of the disc of radius @a r about (@a cx,
    @a cy) inside the reference triangle, exactly: Green's theorem on the
    boundary of the intersection, its edge pieces inside the disc and its
    arcs inside the triangle. */
void DiscInTriangle(real_t cx, real_t cy, real_t r, real_t &area,
                    real_t &arc)
{
   const real_t X[3] = {0, 1, 0}, Y[3] = {0, 0, 1};
   area = arc = 0.0;
   std::vector<real_t> th;
   for (int e = 0; e < 3; e++)
   {
      const real_t ax = X[e], ay = Y[e];
      const real_t dx = X[(e + 1) % 3] - ax, dy = Y[(e + 1) % 3] - ay;
      const real_t fx = ax - cx, fy = ay - cy;
      const real_t qa = dx * dx + dy * dy, qb = 2 * (fx * dx + fy * dy);
      const real_t qc = fx * fx + fy * fy - r * r;
      std::vector<real_t> ts = {0.0};
      const real_t disc = qb * qb - 4 * qa * qc;
      if (disc > 0)
      {
         const real_t roots[2] = {(-qb - std::sqrt(disc)) / (2 * qa),
                                  (-qb + std::sqrt(disc)) / (2 * qa)
                                 };
         for (real_t t : roots)
         {
            if (t > 0 && t < 1)
            {
               ts.push_back(t);
               th.push_back(std::atan2(ay + t * dy - cy, ax + t * dx - cx));
            }
         }
      }
      ts.push_back(1.0);
      for (size_t k = 0; k + 1 < ts.size(); k++)
      {
         const real_t tm = 0.5 * (ts[k] + ts[k + 1]);
         const real_t mx = ax + tm * dx - cx, my = ay + tm * dy - cy;
         if (mx * mx + my * my < r * r)
         {
            const real_t px = ax + ts[k] * dx, py = ay + ts[k] * dy;
            const real_t qx = ax + ts[k + 1] * dx, qy = ay + ts[k + 1] * dy;
            area += 0.5 * (px * qy - py * qx);
         }
      }
   }
   if (th.empty()) { th.push_back(0.0); }
   std::sort(th.begin(), th.end());
   th.push_back(th[0] + 2 * M_PI);
   for (size_t k = 0; k + 1 < th.size(); k++)
   {
      const real_t t1 = th[k], t2 = th[k + 1], tm = 0.5 * (t1 + t2);
      const real_t x = cx + r * std::cos(tm), y = cy + r * std::sin(tm);
      if (t2 > t1 && x > 0 && y > 0 && x + y < 1)
      {
         area += 0.5 * (r * r * (t2 - t1)
                        + r * (cx * (std::sin(t2) - std::sin(t1))
                               - cy * (std::cos(t2) - std::cos(t1))));
         arc += r * (t2 - t1);
      }
   }
}

/// The disc's level set r^2 - |x - c|^2.
std::function<real_t(real_t, real_t)> DiscLevelSet(real_t cx, real_t cy,
                                                   real_t r)
{
   return [=](real_t x, real_t y)
   { return r * r - (x - cx) * (x - cx) - (y - cy) * (y - cy); };
}

} // namespace simplex_cut

/**
 * @brief The simplex cut rules integrate polynomials exactly wherever the
 * interface is exact, on every configuration the method distinguishes.
 *
 * Linear level sets, so the geometry is exact for any interface order: one
 * signed; a single cut through two edges; a cut through a vertex and the
 * opposite edge; and a zero set lying along an edge, which is no cut through
 * the element. Each side is a polygon whose moments are computed exactly by
 * splitting it into triangles, and the interface is a segment.
 */
TEST_CASE("Simplex cut rules are exact on every cut configuration",
          "[CutIntegrationRules]")
{
   using namespace simplex_cut;
   const int order = 4;
   const int m = GENERATE(1, 2, 3);
   CAPTURE(m);
   SimplexCutIntegrationRules cut(order, m);
   H1_TriangleElement fe1(1), fe2(2);
   IntegrationRule in, out, surf;
   const real_t tol = 1e-12;

   SECTION("one-signed")
   {
      const Vector d = Dofs(fe1, [](real_t x, real_t y) { return x + y + 0.5; });
      CHECK(cut.Classify(fe1, d) == SimplexCutIntegrationRules::Region::Inside);
      cut.GetRules(fe1, d, 0.0, in, out, surf);
      CHECK(Moment(in, 0, 0) == MFEM_Approx(0.5, tol));
      CHECK(out.GetNPoints() == 0);
      CHECK(surf.GetNPoints() == 0);
      // and against a threshold above it everywhere
      CHECK(cut.Classify(fe1, d, 5.0) ==
            SimplexCutIntegrationRules::Region::Outside);
   }

   SECTION("a single cut through two edges")
   {
      const Vector d = Dofs(fe1, [](real_t x, real_t y) { return x + y - 0.6; });
      CHECK(cut.Classify(fe1, d) == SimplexCutIntegrationRules::Region::Cut);
      cut.GetRules(fe1, d, 0.0, in, out, surf);
      const real_t TX[3] = {0, 1, 0}, TY[3] = {0, 0, 1};
      const real_t SX[3] = {0, 0.6, 0}, SY[3] = {0, 0, 0.6};
      for (int a = 0; a <= order; a++)
      {
         for (int b = 0; a + b <= order; b++)
         {
            CAPTURE(a, b);
            const real_t small = TriMoment(SX, SY, a, b);
            CHECK(Moment(out, a, b) == MFEM_Approx(small, tol));
            CHECK(Moment(in, a, b) ==
                  MFEM_Approx(TriMoment(TX, TY, a, b) - small, tol));
            // On the segment from (0.6, 0) to (0, 0.6), length 0.6 sqrt(2).
            const IntegrationRule &ir = IntRules.Get(Geometry::SEGMENT, a + b + 1);
            real_t ex = 0.0;
            for (int q = 0; q < ir.GetNPoints(); q++)
            {
               const real_t s = ir.IntPoint(q).x;
               ex += ir.IntPoint(q).weight * 0.6 * std::sqrt(2.0)
                     * std::pow(0.6 * (1 - s), a) * std::pow(0.6 * s, b);
            }
            CHECK(Moment(surf, a, b) == MFEM_Approx(ex, tol));
         }
      }
   }

   SECTION("through a vertex")
   {
      // Zero at (0,0), crossing the opposite edge at (0.5, 0.5).
      const Vector d = Dofs(fe1, [](real_t x, real_t y) { return x - y; });
      cut.GetRules(fe1, d, 0.0, in, out, surf);
      const real_t AX[3] = {0, 1, 0.5}, AY[3] = {0, 0, 0.5};
      const real_t BX[3] = {0, 0.5, 0}, BY[3] = {0, 0.5, 1};
      for (int a = 0; a <= order; a++)
      {
         for (int b = 0; a + b <= order; b++)
         {
            CAPTURE(a, b);
            CHECK(Moment(in, a, b) == MFEM_Approx(TriMoment(AX, AY, a, b), tol));
            CHECK(Moment(out, a, b) == MFEM_Approx(TriMoment(BX, BY, a, b), tol));
         }
      }
      CHECK(Moment(surf, 0, 0) == MFEM_Approx(std::sqrt(0.5), tol));
   }

   SECTION("zero along an edge")
   {
      // x + y - 1 vanishes on the hypotenuse and is negative inside.
      const Vector d = Dofs(fe1, [](real_t x, real_t y) { return x + y - 1.0; });
      cut.GetRules(fe1, d, 0.0, in, out, surf);
      CHECK(in.GetNPoints() == 0);
      CHECK(Moment(out, 0, 0) == MFEM_Approx(0.5, tol));
      CHECK(Moment(out, 2, 1) ==
            MFEM_Approx(TriMoment(std::array<real_t, 3> {0, 1, 0}.data(),
                                  std::array<real_t, 3> {0, 0, 1}.data(), 2, 1),
                        tol));
      CHECK(surf.GetNPoints() == 0);
   }

}

/**
 * @brief A pocket, a curve tangent to an edge, a closed curve inside one
 * element, a tangency, and a disc's area and perimeter converging with the
 * interface order, also where the circle is tangent to mesh lines.
 *
 * A pocket -- a parabola entering and leaving through one edge -- is no
 * single simple triangle and must be subdivided; a curve touching an edge
 * must be split at the touch. Neither interface is a polynomial graph over
 * the pieces' chords, so the area must improve with the interface order. A
 * circle wholly inside a triangle crosses no edge, so no sampling of the
 * vertices or edges sees it; the Bernstein certificate does, and subdivision
 * resolves it. A level set touching zero along a line inside the element
 * does not change sign; the cut rules must give the whole triangle to its
 * side. On meshes of a square, a disc's area and perimeter must converge
 * faster than the interface order + 1/2 (measured: about 2m for m >= 2),
 * also with the circle tangent to mesh lines.
 */
TEST_CASE("Simplex cut rules find closed curves and converge on a disc",
          "[CutIntegrationRules]")
{
   using namespace simplex_cut;
   H1_TriangleElement fe2(2);
   IntegrationRule in, out, surf;

   SECTION("a pocket")
   {
      // phi > 0 under the parabola y = 2 (0.04 - (x - 0.5)^2), which meets
      // the bottom edge at x = 0.3 and 0.7: area 2 (0.016 - 0.016 / 3). No
      // simple triangle holds it whole, so it is subdivided, and on a
      // sub-triangle's chord the parabola is not a polynomial graph: the
      // interface is approximated, and must improve with its order.
      const Vector d = Dofs(fe2, [](real_t x, real_t y)
      { return 2 * (0.04 - (x - 0.5) * (x - 0.5)) - y; });
      const real_t area = 2.0 * (0.016 - 0.016 / 3.0);
      real_t prev = 2.0;   // order 1 is a chord across each half: 16%
      for (int m = 1; m <= 3; m++)
      {
         CAPTURE(m);
         SimplexCutIntegrationRules cut(4, m);
         CHECK(cut.Classify(fe2, d) == SimplexCutIntegrationRules::Region::Cut);
         cut.GetRules(fe2, d, 0.0, in, out, surf);
         CHECK(Moment(in, 0, 0) + Moment(out, 0, 0) == MFEM_Approx(0.5));
         const real_t err = std::abs(Moment(in, 0, 0) - area) / area;
         CHECK(err < 0.1 * prev);
         prev = err;
      }
      CHECK(prev < 1e-5);
   }

   SECTION("a curve tangent to an edge")
   {
      // phi = y - 2 (x - 1/2)^2 touches the bottom edge at (1/2, 0), a
      // double root no sign test on that edge sees, and leaves through the
      // left edge at y = 1/2 and the hypotenuse at x* = (1 + sqrt 5) / 4.
      // The touch is the bottom edge's midpoint, a vertex of the first
      // subdivision.
      const Vector d = Dofs(fe2, [](real_t x, real_t y)
      { return y - 2 * (x - 0.5) * (x - 0.5); });
      const real_t xs = (1 + std::sqrt(5.0)) / 4;
      auto F = [](real_t x)
      { return x - x * x / 2 - 2.0 / 3.0 * std::pow(x - 0.5, 3); };
      const real_t area = F(xs) - F(0);
      real_t prev = 1.0;
      for (int m = 1; m <= 3; m++)
      {
         CAPTURE(m);
         SimplexCutIntegrationRules cut(4, m);
         cut.GetRules(fe2, d, 0.0, in, out, surf);
         CHECK(Moment(in, 0, 0) + Moment(out, 0, 0) == MFEM_Approx(0.5));
         const real_t err = std::abs(Moment(in, 0, 0) - area) / area;
         // Measured 3.3e-2, 6.6e-3, 7.0e-4: one element against the whole
         // curve, and next to the touch vertex the curve leaves its chord's
         // end tangentially, which a polynomial over the chord approximates
         // slowly. The discs below measure the rate under refinement.
         CHECK(err < 0.25 * prev);
         prev = err;
      }
      CHECK(prev < 1e-3);
   }

   SECTION("a touch away from every subdivision point")
   {
      // The touch at (a, 0), a = 0.5123, is a vertex of neither the
      // triangle nor any of its subdivisions: the split there resolves it,
      // so the rules must not depend on max_depth (a triangle left to the
      // whole-triangle fallback would). Along an edge from the touch vertex
      // phi's sign is round-off, which must not read as a crossing.
      const real_t a = 0.5123;
      const Vector d = Dofs(fe2, [a](real_t x, real_t y)
      { return y - 2 * (x - a) * (x - a); });
      const real_t xs = ((4 * a - 1) + std::sqrt((4 * a - 1) * (4 * a - 1)
                                                 - 8 * (2 * a * a - 1))) / 4;
      auto G = [a](real_t x)
      { return x - x * x / 2 - 2.0 / 3.0 * std::pow(x - a, 3); };
      const real_t area = G(xs) - G(0);
      real_t prev = 2.0;
      for (int m = 1; m <= 3; m++)
      {
         CAPTURE(m);
         IntegrationRule in3, out3, surf3;
         SimplexCutIntegrationRules(4, m, 3).GetRules(fe2, d, 0.0, in3, out3,
                                                      surf3);
         SimplexCutIntegrationRules(4, m, 6).GetRules(fe2, d, 0.0, in, out,
                                                      surf);
         CHECK(in.GetNPoints() == in3.GetNPoints());
         CHECK(surf.GetNPoints() == surf3.GetNPoints());
         CHECK(Moment(in, 0, 0) == MFEM_Approx(Moment(in3, 0, 0)));
         const real_t err = std::abs(Moment(in, 0, 0) - area) / area;
         // measured 1.3e-1, 7.0e-3, 8.1e-4: the curve leaves the touch
         // vertex tangentially, which a polynomial over a chord from it
         // approximates slowly
         CHECK(err < 0.25 * prev);
         prev = err;
      }
   }

   SECTION("a closed curve and a tangency")
   {
      // A circle crossing no edge: only the certificate sees it.
      const real_t r0 = 0.12;
      const Vector d = Dofs(fe2, [r0](real_t x, real_t y)
      { return r0 * r0 - (x - 0.3) * (x - 0.3) - (y - 0.3) * (y - 0.3); });
      SimplexCutIntegrationRules cut(4, 3, 8);
      CHECK(cut.Classify(fe2, d) == SimplexCutIntegrationRules::Region::Cut);
      cut.GetRules(fe2, d, 0.0, in, out, surf);
      CHECK(std::abs(Moment(in, 0, 0) / (M_PI * r0 * r0) - 1) < 1e-4);
      CHECK(std::abs(Moment(surf, 0, 0) / (2 * M_PI * r0) - 1) < 1e-4);
      CHECK(Moment(in, 0, 0) + Moment(out, 0, 0) == MFEM_Approx(0.5));

      const Vector t = Dofs(fe2, [](real_t x, real_t y)
      { return (x + y - 0.5) * (x + y - 0.5); });
      cut.GetRules(fe2, t, 0.0, in, out, surf);
      CHECK(Moment(in, 0, 0) == MFEM_Approx(0.5, 1e-12));
      CHECK(out.GetNPoints() == 0);
   }

   SECTION("disc area and perimeter")
   {
      // A circle in general position; one tangent to the mesh lines
      // x = +-1/2 at mesh vertices; and one tangent to them inside edges.
      const int m = GENERATE(1, 2, 3);
      const int cfg = GENERATE(0, 1, 2);
      CAPTURE(m, cfg);
      const real_t R = (cfg == 0) ? 0.7 : 0.5, cy = (cfg == 2) ? 0.013 : 0.0;
      real_t first_a = 0, first_p = 0, ea = 0, ep = 0;
      for (int n : {8, 16, 32, 64})
      {
         Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, true, 2.0,
                                           2.0);
         mesh.Transform([](const Vector &a, Vector &b)
         { b = a; b(0) -= 1.0; b(1) -= 1.0; });
         FunctionCoefficient phi([R, cy](const Vector &x)
         { return R * R - x(0) * x(0) - (x(1) - cy) * (x(1) - cy); });
         SimplexCutIntegrationRules cut(4, phi, 2, m);
         real_t area = 0.0, perim = 0.0;
         for (int e = 0; e < mesh.GetNE(); e++)
         {
            ElementTransformation &T = *mesh.GetElementTransformation(e);
            Vector d(fe2.GetDof());
            fe2.Project(phi, T, d);
            cut.GetRules(fe2, d, 0.0, in, out, surf);
            for (int i = 0; i < in.GetNPoints(); i++)
            {
               T.SetIntPoint(&in.IntPoint(i));
               area += in.IntPoint(i).weight * T.Weight();
            }
            Vector w;
            cut.GetSurfaceWeights(T, surf, w);
            for (int i = 0; i < surf.GetNPoints(); i++)
            {
               perim += surf.IntPoint(i).weight * w(i);
            }
         }
         ea = std::abs(area - M_PI * R * R);
         ep = std::abs(perim - 2 * M_PI * R);
         if (n == 8) { first_a = ea; first_p = ep; }
      }
      // The mean rate over three doublings: the signed errors cancel
      // erratically between single steps. Measured about 2, 4 and 6 at
      // orders 1, 2 and 3 (2.0-2.4, 3.9-4.5, 6.2-7.0 over the three
      // circles, area and perimeter).
      CHECK(std::log2(first_a / ea) / 3 > m + 0.5);
      CHECK(std::log2(first_p / ep) / 3 > m + 0.5);
   }
}

/**
 * @brief A simple triangle is one whose zero set is a single graph over the
 * chord, and the interface element can be held to a resolution.
 *
 * The crossings on the edges and the root searches along the chord's normals
 * see nothing between the normals and nothing of a second crossing on one
 * normal. Two level sets that were accepted as simple without being so: a
 * bubble that raises an island beside a corner cut (linear on every edge,
 * two edges cut once, the third not at all), and a disc whose arc bulges
 * back over its chord's ends. Both are integrated once phi is certified
 * monotone along the chord's normal. Then the optional resolution, which
 * takes a whole-element disc to round-off at a low interface order, and the
 * last level, where neither check is asked for.
 */
TEST_CASE("Simplex cut rules trace only a graph over the chord",
          "[CutIntegrationRules]")
{
   using namespace simplex_cut;
   IntegrationRule in, out, surf;

   SECTION("an island beside a cut")
   {
      // Degree 5. Reference by a 40-digit quadrature in x of the length of
      // {phi > 0} in y (mpmath roots of the quartic in y; x split at every
      // topology change). The corner triangle alone is 0.005: the island
      // was lost. Measured 1.2e-8 and 6e-12 at orders 6 and 10.
      L2_TriangleElement fe5(5, BasisType::GaussLobatto);
      const Vector d = Dofs(fe5, [](real_t x, real_t y)
      { return (0.1 - x - y) + 40 * x * y * (1 - x - y) * (x + y) * (x + y); });
      const real_t area = 0.0733640909973160;
      for (int m : {6, 10})
      {
         CAPTURE(m);
         SimplexCutIntegrationRules(14, m, 6).GetRules(fe5, d, 0.0, in, out,
                                                       surf);
         CHECK(std::abs(Weight(in) - area) < 1e-6 * area);
         CHECK(Weight(in) + Weight(out) == MFEM_Approx(0.5));
      }
   }

   SECTION("an arc that bulges back over its chord")
   {
      // Vertex 0 just inside the disc; the arc from (0, 0.53) to (0.33, 0)
      // is more than a semicircle over its chord. Measured 4e-11 (area) and
      // 9e-11 (arc) at order 8, where it was 5e-4.
      L2_TriangleElement fe2(2, BasisType::GaussLobatto);
      const real_t cx = 0.16504, cy = 0.26465, r = 0.3125;
      real_t area, arc;
      DiscInTriangle(cx, cy, r, area, arc);
      SimplexCutIntegrationRules(8, 8, 24).GetRules(
         fe2, Dofs(fe2, DiscLevelSet(cx, cy, r)), 0.0, in, out, surf);
      CHECK(std::abs(Weight(in) - area) < 1e-9);
      CHECK(std::abs(Weight(surf) - arc) < 1e-9);
   }

   SECTION("a disc slid across the triangle, at a resolution")
   {
      // Through a bulging arc, vertex events and tangency to the bottom
      // edge at t = 1/2. With the resolution every position is at
      // round-off, so the rule cannot jump where the configuration does.
      // Measured worst 4e-15 at order 8, where without the resolution it is
      // 8e-7 (and without the certificate 5e-4). Order 2 gives 8e-14, but
      // at 30x the cost.
      L2_TriangleElement fe2(2, BasisType::GaussLobatto);
      const int m = 8;
      SimplexCutIntegrationRules cut(8, m, 24, 1e-14);
      real_t worst = 0.0;
      for (int i = 0; i <= 32; i++)
      {
         const real_t t = i / 32.0;
         const real_t cx = -0.375 + 1.75 * t, cy = 0.3125 + 0.25 * (t - 0.5);
         real_t area, arc;
         DiscInTriangle(cx, cy, 0.3125, area, arc);
         cut.GetRules(fe2, Dofs(fe2, DiscLevelSet(cx, cy, 0.3125)), 0.0, in,
                      out, surf);
         worst = std::max(worst, std::abs(Weight(in) - area));
      }
      CHECK(worst < 1e-12);
   }

   SECTION("the resolution")
   {
      // A disc of radius 0.6 about vertex 0, one cut: 5.5e-5 in area at
      // order 2 without the resolution, round-off with it.
      L2_TriangleElement fe2(2, BasisType::GaussLobatto);
      const Vector d = Dofs(fe2, DiscLevelSet(0.0, 0.0, 0.6));
      real_t area, arc;
      DiscInTriangle(0.0, 0.0, 0.6, area, arc);
      SimplexCutIntegrationRules(8, 2, 24).GetRules(fe2, d, 0.0, in, out,
                                                    surf);
      CHECK(std::abs(Weight(in) - area) > 1e-6);
      SimplexCutIntegrationRules(8, 2, 24, 1e-14).GetRules(fe2, d, 0.0, in,
                                                           out, surf);
      CHECK(std::abs(Weight(in) - area) < 1e-13);
      CHECK(std::abs(Weight(surf) - arc) < 1e-13);

      // Where the interface is exact the resolution asks for nothing, even
      // one below round-off: a point whose |phi| is in the zero band is on
      // the curve. (Without that, every triangle along the line subdivides
      // to max_depth: 2^depth of them, hence the small depth here.)
      H1_TriangleElement fe1(1);
      const Vector l = Dofs(fe1, [](real_t x, real_t y)
      { return 0.3 - x - 0.7 * y; });
      IntegrationRule in0, out0, surf0;
      SimplexCutIntegrationRules(4, 2, 8).GetRules(fe1, l, 0.0, in0, out0,
                                                   surf0);
      SimplexCutIntegrationRules(4, 2, 8, 1e-300).GetRules(fe1, l, 0.0, in,
                                                           out, surf);
      CHECK(in.GetNPoints() == in0.GetNPoints());
      CHECK(surf.GetNPoints() == surf0.GetNPoints());
   }

   SECTION("neither check at the last level")
   {
      // At max_depth a triangle the crossings accept is traced, which is
      // better than the whole-triangle fallback: with max_depth 0 the
      // island's element is the corner cut alone, as before the
      // certificate, and the resolution changes nothing.
      L2_TriangleElement fe5(5, BasisType::GaussLobatto);
      const Vector d = Dofs(fe5, [](real_t x, real_t y)
      { return (0.1 - x - y) + 40 * x * y * (1 - x - y) * (x + y) * (x + y); });
      SimplexCutIntegrationRules(14, 6, 0).GetRules(fe5, d, 0.0, in, out,
                                                    surf);
      CHECK(Weight(in) == MFEM_Approx(0.005061982257, 1e-9));
      IntegrationRule in1, out1, surf1;
      SimplexCutIntegrationRules(14, 6, 0, 1e-14).GetRules(fe5, d, 0.0, in1,
                                                           out1, surf1);
      CHECK(in1.GetNPoints() == in.GetNPoints());
      CHECK(Weight(in1) == Weight(in));
   }
}
