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

// Implementation of Surface and Cutcell IntegrationRule(s) classes

#include "fem.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace std;

namespace mfem
{

void CutIntegrationRules::SetOrder(int order)
{
   MFEM_VERIFY(order > 0, "Invalid input");
   Order = order;
}

void CutIntegrationRules::SetLevelSetProjectionOrder(int order)
{
   MFEM_VERIFY(order > 0, "Invalid input");
   lsOrder = order;
}

#ifdef MFEM_USE_ALGOIM
void AlgoimIntegrationRules::GetSurfaceIntegrationRule(ElementTransformation
                                                       &Tr,
                                                       IntegrationRule &result)
{
   GenerateLSVector(Tr,LvlSet);

   const int dim=pe->GetDim();
   int np1d=CutIntegrationRules::Order/2+1;
   if (dim==2)
   {
      LevelSet2D ls(pe,lsvec);
      auto q = Algoim::quadGen<2>(ls,Algoim::BoundingBox<real_t,2>(0.0,1.0),
                                  2, -1, np1d);
      result.SetSize(q.nodes.size());
      result.SetOrder(CutIntegrationRules::Order);
      for (size_t i=0; i<q.nodes.size(); i++)
      {
         IntegrationPoint& ip=result.IntPoint(i);
         ip.Set2w(q.nodes[i].x(0),q.nodes[i].x(1),q.nodes[i].w);
      }
   }
   else
   {
      LevelSet3D ls(pe,lsvec);
      auto q = Algoim::quadGen<3>(ls,Algoim::BoundingBox<real_t,3>(0.0,1.0),
                                  3, -1, np1d);

      result.SetSize(q.nodes.size());
      result.SetOrder(CutIntegrationRules::Order);
      for (size_t i=0; i<q.nodes.size(); i++)
      {
         IntegrationPoint& ip=result.IntPoint(i);
         ip.Set(q.nodes[i].x(0),q.nodes[i].x(1),q.nodes[i].x(2),q.nodes[i].w);
      }
   }

}

void AlgoimIntegrationRules::GetVolumeIntegrationRule(ElementTransformation &Tr,
                                                      IntegrationRule &result,
                                                      const IntegrationRule *sir)
{
   GenerateLSVector(Tr,LvlSet);

   const int dim=pe->GetDim();
   int np1d=CutIntegrationRules::Order/2+1;
   if (dim==2)
   {
      LevelSet2D ls(pe,lsvec);
      auto q = Algoim::quadGen<2>(ls,Algoim::BoundingBox<real_t,2>(0.0,1.0),
                                  -1, -1, np1d);
      result.SetSize(q.nodes.size());
      result.SetOrder(CutIntegrationRules::Order);
      for (size_t i=0; i<q.nodes.size(); i++)
      {
         IntegrationPoint& ip=result.IntPoint(i);
         ip.Set2w(q.nodes[i].x(0),q.nodes[i].x(1),q.nodes[i].w);
      }
   }
   else
   {
      LevelSet3D ls(pe,lsvec);
      auto q = Algoim::quadGen<3>(ls,Algoim::BoundingBox<real_t,3>(0.0,1.0),
                                  -1, -1, np1d);

      result.SetSize(q.nodes.size());
      result.SetOrder(CutIntegrationRules::Order);
      for (size_t i=0; i<q.nodes.size(); i++)
      {
         IntegrationPoint& ip=result.IntPoint(i);
         ip.Set(q.nodes[i].x(0),q.nodes[i].x(1),q.nodes[i].x(2),q.nodes[i].w);
      }
   }

}

void AlgoimIntegrationRules::GetSurfaceWeights(ElementTransformation &Tr,
                                               const IntegrationRule &sir,
                                               Vector &weights)
{
   GenerateLSVector(Tr,LvlSet);

   DenseMatrix bmat; // gradients of the shape functions in isoparametric space
   DenseMatrix pmat; // gradients of the shape functions in physical space
   Vector inormal; // normal to the level set in isoparametric space
   Vector tnormal; // normal to the level set in physical space
   bmat.SetSize(pe->GetDof(),pe->GetDim());
   pmat.SetSize(pe->GetDof(),pe->GetDim());
   inormal.SetSize(pe->GetDim());
   tnormal.SetSize(pe->GetDim());

   weights.SetSize(sir.GetNPoints());

   for (int j = 0; j < sir.GetNPoints(); j++)
   {
      const IntegrationPoint &ip = sir.IntPoint(j);
      Tr.SetIntPoint(&ip);
      pe->CalcDShape(ip,bmat);
      Mult(bmat, Tr.InverseJacobian(), pmat);
      // compute the normal to the LS in isoparametric space
      bmat.MultTranspose(lsvec,inormal);
      // compute the normal to the LS in physical space
      pmat.MultTranspose(lsvec,tnormal);
      weights[j]= tnormal.Norml2() / inormal.Norml2();
   }

}

void AlgoimIntegrationRules::GenerateLSVector(ElementTransformation &Tr,
                                              Coefficient* lvlset)
{
   //check if the coefficient is already projected
   if (currentElementNo==Tr.ElementNo)
   {
      if (currentLvlSet==lvlset)
      {
         if (currentGeometry==Tr.GetGeometryType())
         {
            return;
         }
      }
   }

   currentElementNo=Tr.ElementNo;

   if (currentGeometry!=Tr.GetGeometryType())
   {
      delete le;
      delete pe;
      currentGeometry=Tr.GetGeometryType();
      if (Tr.GetGeometryType()==Geometry::Type::SQUARE)
      {
         pe=new H1Pos_QuadrilateralElement(lsOrder);
         le=new H1_QuadrilateralElement(lsOrder);
      }
      else if (Tr.GetGeometryType()==Geometry::Type::CUBE)
      {
         pe=new H1Pos_HexahedronElement(lsOrder);
         le=new H1_HexahedronElement(lsOrder);
      }
      else
      {
         MFEM_ABORT("Currently MFEM + Algoim supports only quads and hexes.");
      }

      T.SetSize(pe->GetDof());
      pe->Project(*le,Tr,T);
      //The transformation matrix depends only on the geometry for change of basis
   }

   currentLvlSet=lvlset;
   const IntegrationRule &ir=le->GetNodes();
   lsvec.SetSize(ir.GetNPoints());
   lsfun.SetSize(ir.GetNPoints());
   for (int i=0; i<ir.GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir.IntPoint(i);
      Tr.SetIntPoint(&ip);
      lsfun(i)=lvlset->Eval(Tr,ip);
   }
   T.Mult(lsfun,lsvec);
}

#endif

#ifdef MFEM_USE_LAPACK

void MomentFittingIntRules::InitSurface(int order, Coefficient& levelset,
                                        int lsO, ElementTransformation& Tr)
{
   Init(order, levelset, lsO);
   dim = Tr.GetDimension();
   if (Tr.GetDimension() == 1)
   {
      nBasis = -1;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Geometry::SEGMENT, 0);
   }
   else
   {
      if (Tr.GetDimension() == 2)
      {
         nBasis = 2 * (Order + 1) + static_cast<int>(Order * (Order + 1) / 2);
      }
      else if (Tr.GetDimension() == 3)
      {
         if (Order== 0) { nBasis = 3; }
         else if (Order== 1) { nBasis = 11; }
         else if (Order== 2) { nBasis = 26; }
         else if (Order== 3) { nBasis = 50; }
         else if (Order== 4) { nBasis = 85; }
         else if (Order== 5) { nBasis = 133; }
         else if (Order== 6) { nBasis = 196; }
         else if (Order>= 7) { nBasis = 276; Order = 7; }
      }

      // compute the quadrature points
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Tr.GetGeometryType(), qorder);
      for (; ir.GetNPoints() <= nBasis; qorder++)
      {
         ir = irs.Get(Tr.GetGeometryType(), qorder);
      }
   }
}

void MomentFittingIntRules::InitVolume(int order, Coefficient& levelset,
                                       int lsO, ElementTransformation& Tr)
{
   order++;
   InitSurface(order, levelset, lsO, Tr);
   Order--;

   nBasisVolume = 0;
   if (Tr.GetDimension() == 1)
   {
      nBasisVolume = -1;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      ir = irs.Get(Geometry::SEGMENT, Order);
   }
   else
   {
      if (Tr.GetDimension() == 2)
      {
         nBasisVolume = (int)((Order + 1) * (Order + 2) / 2);
      }
      else if (Tr.GetDimension() == 3)
      {
         for (int p = 0; p <= Order; p++)
         {
            nBasisVolume +=(int)((p + 1) * (p + 2) / 2);
         }
      }

      // assemble the matrix
      DenseMatrix Mat(nBasisVolume, ir.GetNPoints());
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         Vector shape;
         if (Tr.GetDimension() == 2)
         {
            Basis2D(ir.IntPoint(ip), shape);
         }
         else if (Tr.GetDimension() == 3)
         {
            Basis3D(ir.IntPoint(ip), shape);
         }

         Mat.SetCol(ip, shape);
      }

      // compute the SVD for the matrix
      VolumeSVD = new DenseMatrixSVD(Mat, 'A', 'A');
      VolumeSVD->Eval(Mat);
   }

}

void MomentFittingIntRules::ComputeFaceWeights(ElementTransformation& Tr)
{
   int elem = Tr.ElementNo;
   const Mesh *mesh = Tr.mesh;

   if (FaceIP.Size() == 0)
   {
      FaceWeightsComp.SetSize(mesh->GetNFaces());
      FaceWeightsComp = 0.;
   }

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Array<int> faces;
   Array<int> cor;
   mesh->GetElementFaces(elem, faces, cor);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      if (FaceWeightsComp(faces[face]) == 0.)
      {
         FaceWeightsComp(faces[face]) = 1.;
         Array<int> verts;
         mesh->GetFaceVertices(faces[face], verts);
         Vector pointA(mesh->SpaceDimension());
         Vector pointB(mesh->SpaceDimension());
         Vector pointC(mesh->SpaceDimension());
         Vector pointD(mesh->SpaceDimension());
         for (int d = 0; d < mesh->SpaceDimension(); d++)
         {
            pointA(d) = (mesh->GetVertex(verts[0]))[d];
            pointB(d) = (mesh->GetVertex(verts[1]))[d];
            pointC(d) = (mesh->GetVertex(verts[2]))[d];
            pointD(d) = (mesh->GetVertex(verts[3]))[d];
         }

         // TODO - don't we lose the curvature with this local mesh setup?
         Mesh local_mesh(2,4,1,0,3);
         local_mesh.AddVertex(pointA);
         local_mesh.AddVertex(pointB);
         local_mesh.AddVertex(pointC);
         local_mesh.AddVertex(pointD);
         local_mesh.AddQuad(0,1,2,3);
         local_mesh.FinalizeQuadMesh(1);
         IsoparametricTransformation faceTrafo;
         local_mesh.GetElementTransformation(0, &faceTrafo);

         // The 3D face integrals are computed as 2D volumetric integrals.
         // The 2D face integrals are computed as 1D volumetric integrals.
         MomentFittingIntRules FaceRules(Order, *LvlSet, lsOrder);
         IntegrationRule FaceRule;
         FaceRules.GetVolumeIntegrationRule(faceTrafo, FaceRule);
         if (FaceIP.Size() != FaceRule.Size())
         {
            FaceIP.SetSize(FaceRule.Size());
            for (int ip = 0; ip < FaceRule.GetNPoints(); ip++)
            {
               FaceIP[ip].index = ip;
               IntegrationPoint &intp = FaceIP[ip];
               intp.x = FaceRule.IntPoint(ip).x;
               intp.y = FaceRule.IntPoint(ip).y;
               intp.weight = 0.;
            }

            FaceWeights.SetSize(FaceRule.GetNPoints(), mesh->GetNFaces());
            FaceWeights = 0.;

            FaceWeightsComp = 0.;
            FaceWeightsComp(faces[face]) = 1.;
         }

         for (int ip = 0; ip < FaceRule.GetNPoints(); ip++)
         {
            FaceWeights(ip, faces[face]) = FaceRule.IntPoint(ip).weight;
         }
      }
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeSurfaceWeights1D(ElementTransformation& Tr)
{
   IntegrationPoint& intp = ir.IntPoint(0);

   IntegrationPoint ip0;
   ip0.x = 0.;
   IntegrationPoint ip1;
   ip1.x = 1.;
   Tr.SetIntPoint(&ip0);
   if (LvlSet->Eval(Tr, ip0) * LvlSet->Eval(Tr, ip1) < 0.)
   {
      IntegrationPoint ip2;
      ip2.x = .5;
      while (LvlSet->Eval(Tr, ip2) > tol_1
             || LvlSet->Eval(Tr, ip2) < -tol_1)
      {
         if (LvlSet->Eval(Tr, ip0) * LvlSet->Eval(Tr, ip2) < 0.)
         {
            ip1.x = ip2.x;
         }
         else
         {
            ip0.x = ip2.x;
         }

         ip2.x = (ip1.x + ip0.x) / 2.;
      }
      intp.x = ip2.x;
      intp.weight = 1. / Tr.Weight();
   }
   else if (LvlSet->Eval(Tr, ip0) > 0. && LvlSet->Eval(Tr, ip1) <= tol_1)
   {
      intp.x = 1.;
      intp.weight = 1. / Tr.Weight();
   }
   else if (LvlSet->Eval(Tr, ip1) > 0. && LvlSet->Eval(Tr, ip0) <= tol_1)
   {
      intp.x = 0.;
      intp.weight = 1. / Tr.Weight();
   }
   else
   {
      intp.x = .5;
      intp.weight = 0.;
   }
}

double bisect(ElementTransformation &Tr, Coefficient *LvlSet)
{
   IntegrationPoint intp;

   IntegrationPoint ip0;
   ip0.x = 0.;
   IntegrationPoint ip1;
   ip1.x = 1.;
   Tr.SetIntPoint(&ip0);
   if (LvlSet->Eval(Tr, ip0) * LvlSet->Eval(Tr, ip1) < 0.)
   {
      IntegrationPoint ip2;
      ip2.x = .5;
      while (LvlSet->Eval(Tr, ip2) > 1e-12
             || LvlSet->Eval(Tr, ip2) < -1e-12)
      {
         if (LvlSet->Eval(Tr, ip0) * LvlSet->Eval(Tr, ip2) < 0.)
         {
            ip1.x = ip2.x;
         }
         else
         {
            ip0.x = ip2.x;
         }

         ip2.x = (ip1.x + ip0.x) / 2.;
      }
      intp.x = ip2.x;
      intp.weight = 1. / Tr.Weight();
   }
   else if (LvlSet->Eval(Tr, ip0) > 0. && LvlSet->Eval(Tr, ip1) <= 1e-12)
   {
      intp.x = 1.;
      intp.weight = 1. / Tr.Weight();
   }
   else if (LvlSet->Eval(Tr, ip1) > 0. && LvlSet->Eval(Tr, ip0) <= 1e-12)
   {
      intp.x = 0.;
      intp.weight = 1. / Tr.Weight();
   }
   else
   {
      intp.x = .5;
      intp.weight = 0.;
   }

   return intp.x;
}

void MomentFittingIntRules::ComputeVolumeWeights1D(ElementTransformation& Tr)
{
   IntegrationRules irs(0, Quadrature1D::GaussLegendre);
   IntegrationRule ir2 = irs.Get(Geometry::SEGMENT, ir.GetOrder());

   IntegrationPoint ip0;
   ip0.x = 0.;
   IntegrationPoint ip1;
   ip1.x = 1.;
   Tr.SetIntPoint(&ip0);
   if (LvlSet->Eval(Tr, ip0) * LvlSet->Eval(Tr, ip1) < 0.)
   {
      Vector tempX(ir.GetNPoints());
      real_t length;
      if (LvlSet->Eval(Tr, ip0) > 0.)
      {
         length = bisect(Tr, LvlSet);
         for (int ip = 0; ip < ir.GetNPoints(); ip++)
         {
            IntegrationPoint &intp = ir.IntPoint(ip);
            intp.x = ir2.IntPoint(ip).x * length;
            intp.weight = ir2.IntPoint(ip).weight * length;
         }
      }
      else
      {
         length = 1. - bisect(Tr, LvlSet);
         for (int ip = 0; ip < ir.GetNPoints(); ip++)
         {
            IntegrationPoint &intp = ir.IntPoint(ip);
            intp.x = bisect(Tr, LvlSet) + ir2.IntPoint(ip).x * length;
            intp.weight = ir2.IntPoint(ip).weight * length;
         }
      }
   }
   else if (LvlSet->Eval(Tr, ip0) <= -tol_1
            || LvlSet->Eval(Tr, ip1) <= -tol_1)
   {
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         IntegrationPoint &intp = ir.IntPoint(ip);
         intp.x = ir2.IntPoint(ip).x;
         intp.weight = 0.;
      }
   }
   else
   {
      ir = ir2;
   }
}

void MomentFittingIntRules::ComputeSurfaceWeights2D(ElementTransformation& Tr)
{
   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   DenseMatrix Mat(nBasis, ir.GetNPoints());
   Mat = 0.;
   Vector RHS(nBasis);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   bool element_int = false;
   bool interior = true;
   Array<bool> edge_int;

   DenseMatrix PointA(me->GetNEdges(), Trafo.GetSpaceDim());
   DenseMatrix PointB(me->GetNEdges(), Trafo.GetSpaceDim());
   Vector edgelength(me->GetNEdges());

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   // find the edges that are intersected by the surface and inside the area
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      enum class Layout {inside, intersected, outside};
      Layout layout;

      const int* vert = me->GetEdgeVertices(edge);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
      }
      Vector edgevec(Trafo.GetSpaceDim());
      subtract(pointA, pointB, edgevec);
      edgelength(edge) = edgevec.Norml2();

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);

      if (LvlSet->Eval(Trafo, ipA) < -tol_1
          || LvlSet->Eval(Trafo, ipB) < -tol_1)
      {
         interior = false;
      }

      if (LvlSet->Eval(Trafo, ipA) > -tol_1
          && LvlSet->Eval(Trafo, ipB) > -tol_1)
      {
         layout = Layout::inside;
      }
      else if (LvlSet->Eval(Trafo, ipA) > tol_2
               && LvlSet->Eval(Trafo, ipB) <= 0.)
      {
         layout = Layout::intersected;
      }
      else if (LvlSet->Eval(Trafo, ipA) <= 0.
               && LvlSet->Eval(Trafo, ipB) > tol_2)
      {
         layout = Layout::intersected;
         Vector temp(pointA.Size());
         temp = pointA;
         pointA = pointB;
         pointB = temp;
      }
      else
      {
         layout = Layout::outside;
      }

      // Store the end points of the (1D) intersected edge.
      if (layout == Layout::intersected)
      {
         Vector pointC(pointA.Size());
         Vector mid(pointA.Size());
         pointC = pointA;
         mid = pointC;
         mid += pointB;
         mid /= 2.;

         IntegrationPoint ip;
         Trafo.TransformBack(mid, ip);

         while (LvlSet->Eval(Trafo, ip) > tol_1
                || LvlSet->Eval(Trafo, ip) < -tol_1)
         {
            if (LvlSet->Eval(Trafo, ip) > tol_1)
            {
               pointC = mid;
            }
            else
            {
               pointB = mid;
            }

            mid = pointC;
            mid += pointB;
            mid /= 2.;
            Trafo.TransformBack(mid, ip);
         }
         pointB = mid;
      }
      PointA.SetRow(edge, pointA);
      PointB.SetRow(edge, pointB);

      if ((layout == Layout::inside || layout == Layout::intersected))
      {
         edge_int.Append(true);
      }
      else
      {
         edge_int.Append(false);
      }
   }

   // Integrate over the 1D edges.
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      if (edge_int[edge] && !interior)
      {
         Vector point0(Trafo.GetSpaceDim());
         Vector point1(Trafo.GetSpaceDim());
         PointA.GetRow(edge, point0);
         PointB.GetRow(edge, point1);

         element_int = true;

         const IntegrationRule *ir2 = &IntRules.Get(Geometry::SEGMENT,
                                                    2*Order+1);

         Vector normal(Trafo.GetDimension());
         normal = 0.;
         if (edge == 0 || edge == 2)
         {
            normal(1) = 1.;
         }
         if (edge == 1 || edge == 3)
         {
            normal(0) = 1.;
         }
         if (edge == 0 || edge == 3)
         {
            normal *= -1.;
         }

         for (int ip = 0; ip < ir2->GetNPoints(); ip++)
         {
            Vector dist(Trafo.GetSpaceDim());
            dist = point1;
            dist -= point0;

            Vector point(Trafo.GetSpaceDim());
            point = dist;
            point *= ir2->IntPoint(ip).x;
            point += point0;

            IntegrationPoint intpoint;
            Trafo.TransformBack(point, intpoint);
            Trafo.SetIntPoint(&intpoint);
            DenseMatrix shapes;
            OrthoBasis2D(intpoint, shapes);
            Vector grad(Trafo.GetDimension());

            for (int dof = 0; dof < nBasis; dof++)
            {
               shapes.GetRow(dof, grad);
               RHS(dof) -= (grad * normal) * ir2->IntPoint(ip).weight
                           * dist.Norml2() / edgelength(edge);
            }
         }
      }
   }

   // do integration over the area for integral over interface
   if (element_int && !interior)
   {
      H1_FECollection fec(lsOrder, 2);
      FiniteElementSpace fes(const_cast<Mesh*>(Tr.mesh), &fec);
      GridFunction LevelSet(&fes);
      LevelSet.ProjectCoefficient(*LvlSet);
      mesh->GetElementTransformation(elem, &Trafo);

      const FiniteElement* fe = fes.GetFE(elem);
      Vector normal(Trafo.GetDimension());
      Vector gradi(Trafo.GetDimension());
      DenseMatrix dshape(fe->GetDof(), Trafo.GetDimension());
      Array<int> dofs;
      fes.GetElementDofs(elem, dofs);

      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         Trafo.SetIntPoint(&(ir.IntPoint(ip)));

         normal = 0.;
         fe->CalcDShape(ir.IntPoint(ip), dshape);
         for (int dof = 0; dof < fe->GetDof(); dof++)
         {
            dshape.GetRow(dof, gradi);
            gradi *= LevelSet(dofs[dof]);
            normal += gradi;
         }
         normal *= (-1. / normal.Norml2());

         DenseMatrix shapes;
         OrthoBasis2D(ir.IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shapes.GetRow(dof, grad);
            Mat(dof, ip) =  (grad * normal);
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasis);
      Vector temp2(ir.GetNPoints());
      DenseMatrixSVD SVD(Mat, 'A', 'A');
      SVD.Eval(Mat);
      SVD.LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasis; i++)
      {
         if (SVD.Singularvalue(i) > tol_1)
         {
            temp2(i) = temp(i) / SVD.Singularvalue(i);
         }
      }
      SVD.RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // save the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeVolumeWeights2D(ElementTransformation& Tr,
                                                   const IntegrationRule* sir)
{
   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Vector RHS(nBasisVolume);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   bool element_int = false;
   bool interior = true;
   Array<bool> edge_int;

   DenseMatrix PointA(me->GetNEdges(), Trafo.GetSpaceDim());
   DenseMatrix PointB(me->GetNEdges(), Trafo.GetSpaceDim());
   Vector edgelength(me->GetNEdges());

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   // find the edges that are intersected by he surface and inside the area
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      enum class Layout {inside, intersected, outside};
      Layout layout;

      const int* vert = me->GetEdgeVertices(edge);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
      }
      Vector edgevec(Trafo.GetSpaceDim());
      subtract(pointA, pointB, edgevec);
      edgelength(edge) = edgevec.Norml2();

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);

      if (LvlSet->Eval(Trafo, ipA) < -tol_1
          || LvlSet->Eval(Trafo, ipB) < -tol_1)
      {
         interior = false;
      }

      if (LvlSet->Eval(Trafo, ipA) > -tol_1
          && LvlSet->Eval(Trafo, ipB) > -tol_1)
      {
         layout = Layout::inside;
      }
      else if (LvlSet->Eval(Trafo, ipA) > tol_2
               && LvlSet->Eval(Trafo, ipB) <= 0.)
      {
         layout = Layout::intersected;
      }
      else if (LvlSet->Eval(Trafo, ipA) <= 0.
               && LvlSet->Eval(Trafo, ipB) > tol_2)
      {
         layout = Layout::intersected;
         Vector temp(pointA.Size());
         temp = pointA;
         pointA = pointB;
         pointB = temp;
      }
      else
      {
         layout = Layout::outside;
      }

      if (layout == Layout::intersected)
      {
         Vector pointC(pointA.Size());
         Vector mid(pointA.Size());
         pointC = pointA;
         mid = pointC;
         mid += pointB;
         mid /= 2.;

         IntegrationPoint ip;
         Trafo.TransformBack(mid, ip);

         while (LvlSet->Eval(Trafo, ip) > tol_1
                || LvlSet->Eval(Trafo, ip) < -tol_1)
         {
            if (LvlSet->Eval(Trafo, ip) > tol_1)
            {
               pointC = mid;
            }
            else
            {
               pointB = mid;
            }

            mid = pointC;
            mid += pointB;
            mid /= 2.;
            Trafo.TransformBack(mid, ip);
         }
         pointB = mid;
      }

      PointA.SetRow(edge, pointA);
      PointB.SetRow(edge, pointB);

      if ((layout == Layout::inside || layout == Layout::intersected))
      {
         edge_int.Append(true);
      }
      else
      {
         edge_int.Append(false);
      }
   }

   // do the integration over the edges
   for (int edge = 0; edge < me->GetNEdges(); edge++)
   {
      if (edge_int[edge] && !interior)
      {
         Vector point0(Trafo.GetSpaceDim());
         Vector point1(Trafo.GetSpaceDim());
         PointA.GetRow(edge, point0);
         PointB.GetRow(edge, point1);

         element_int = true;

         const IntegrationRule *ir2 = &IntRules.Get(Geometry::SEGMENT,
                                                    2*Order+1);
         Vector normal(Trafo.GetDimension());
         normal = 0.;
         if (edge == 0 || edge == 2)
         {
            normal(1) = 1.;
         }
         if (edge == 1 || edge == 3)
         {
            normal(0) = 1.;
         }
         if (edge == 0 || edge == 3)
         {
            normal *= -1.;
         }

         for (int ip = 0; ip < ir2->GetNPoints(); ip++)
         {
            Vector dist(Trafo.GetSpaceDim());
            dist = point1;
            dist -= point0;

            Vector point(Trafo.GetSpaceDim());
            point = dist;
            point *= ir2->IntPoint(ip).x;
            point += point0;

            IntegrationPoint intpoint;
            Trafo.TransformBack(point, intpoint);
            DenseMatrix shapes;
            BasisAD2D(intpoint, shapes);
            Vector adiv(Trafo.GetDimension());

            for (int dof = 0; dof < nBasisVolume; dof++)
            {
               shapes.GetRow(dof, adiv);
               RHS(dof) += (adiv * normal) * ir2->IntPoint(ip).weight
                           * dist.Norml2() / edgelength(edge);
            }
         }
      }
   }

   // Integrate over the interface using the already computed surface rule, and
   // solve the linear system for the weights.
   if (element_int && !interior)
   {
      H1_FECollection fec(lsOrder, 2);
      FiniteElementSpace fes(const_cast<Mesh*>(Tr.mesh), &fec);
      GridFunction LevelSet(&fes);
      LevelSet.ProjectCoefficient(*LvlSet);
      mesh->GetElementTransformation(elem, &Trafo);

      const FiniteElement* fe = fes.GetFE(elem);
      Vector normal(Trafo.GetDimension());
      Vector gradi(Trafo.GetDimension());
      DenseMatrix dshape(fe->GetDof(), Trafo.GetDimension());
      Array<int> dofs;
      fes.GetElementDofs(elem, dofs);

      for (int ip = 0; ip < sir->GetNPoints(); ip++)
      {
         Trafo.SetIntPoint(&(sir->IntPoint(ip)));

         normal = 0.;
         fe->CalcDShape(sir->IntPoint(ip), dshape);
         for (int dof = 0; dof < fe->GetDof(); dof++)
         {
            dshape.GetRow(dof, gradi);
            gradi *= LevelSet(dofs[dof]);
            normal += gradi;
         }
         normal *= (-1. / normal.Norml2());

         DenseMatrix shapes;
         BasisAD2D(sir->IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(2);
            shapes.GetRow(dof, adiv);
            RHS(dof) += (adiv * normal) * sir->IntPoint(ip).weight;
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasisVolume);
      Vector temp2(ir.GetNPoints());
      temp2 = 0.;
      VolumeSVD->LeftSingularvectors().MultTranspose(RHS, temp);
      for (int i = 0; i < nBasisVolume; i++)
      {
         if (VolumeSVD->Singularvalue(i) > tol_1)
         {
            temp2(i) = temp(i) / VolumeSVD->Singularvalue(i);
         }
      }
      VolumeSVD->RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   if (interior)
   {
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      IntegrationRule ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      for (; ir2.GetNPoints() < ir.GetNPoints(); qorder++)
      {
         ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      }
      ir = ir2;
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeSurfaceWeights3D(ElementTransformation& Tr)
{
   ComputeFaceWeights(Tr);

   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   DenseMatrix Mat(nBasis, ir.GetNPoints());
   Mat = 0.;
   Vector RHS(nBasis);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   // Does the element have a positive vertex?
   bool element_int = false;
   // Are all element vertices positive?
   bool interior = true;

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      const int* vert = me->GetFaceVertices(face);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      Vector pointC(Trafo.GetSpaceDim());
      Vector pointD(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
         pointC(d) = (Trafo.mesh->GetVertex(verts[vert[2]]))[d];
         pointD(d) = (Trafo.mesh->GetVertex(verts[vert[3]]))[d];
      }

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);
      IntegrationPoint ipC;
      Trafo.TransformBack(pointC, ipC);
      IntegrationPoint ipD;
      Trafo.TransformBack(pointD, ipD);

      if (LvlSet->Eval(Trafo, ipA) < -tol_1
          || LvlSet->Eval(Trafo, ipB) < -tol_1
          || LvlSet->Eval(Trafo, ipC) < -tol_1
          || LvlSet->Eval(Trafo, ipD) < -tol_1)
      {
         interior = false;
      }

      if (LvlSet->Eval(Trafo, ipA) > -tol_1
          || LvlSet->Eval(Trafo, ipB) > -tol_1
          || LvlSet->Eval(Trafo, ipC) > -tol_1
          || LvlSet->Eval(Trafo, ipD) > -tol_1)
      {
         element_int = true;
      }

      Array<int> faces;
      Array<int> cor;
      mesh->GetElementFaces(elem, faces, cor);

      IsoparametricTransformation Tr1, Tr2;
      FaceElementTransformations FTrans;
      Trafo.mesh->GetFaceElementTransformations(faces[face], FTrans, Tr1, Tr2);
      FTrans.SetIntPoint(&(FaceIP[0]));

      Vector normal(Trafo.GetDimension());
      normal = 0.;
      if (face == 0 || face == 5)
      {
         normal(2) = 1.;
      }
      if (face == 1 || face == 3)
      {
         normal(1) = 1.;
      }
      if (face == 2 || face == 4)
      {
         normal(0) = 1.;
      }
      if (face == 0 || face == 1 || face == 4)
      {
         normal *= -1.;
      }

      for (int ip = 0; ip < FaceIP.Size(); ip++)
      {
         DenseMatrix shape;
         Vector point(3);
         IntegrationPoint ipoint;
         FTrans.Transform(FaceIP[ip], point);
         Trafo.TransformBack(point, ipoint);
         OrthoBasis3D(ipoint, shape);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shape.GetRow(dof, grad);
            RHS(dof) -= (grad * normal) * FaceWeights(ip, faces[face]);
         }
      }
   }

   // If the element is intersected, form the matrix and solve for the weights.
   if (element_int && !interior)
   {
      H1_FECollection fec(lsOrder, 3);
      FiniteElementSpace fes(const_cast<Mesh*>(Tr.mesh), &fec);
      GridFunction LevelSet(&fes);
      LevelSet.ProjectCoefficient(*LvlSet);
      mesh->GetElementTransformation(elem, &Trafo);

      const FiniteElement* fe = fes.GetFE(elem);
      Vector normal(Trafo.GetDimension());
      Vector gradi(Trafo.GetDimension());
      DenseMatrix dshape(fe->GetDof(), Trafo.GetDimension());
      Array<int> dofs;
      fes.GetElementDofs(elem, dofs);

      // Form the matrix.
      for (int ip = 0; ip < ir.GetNPoints(); ip++)
      {
         Trafo.SetIntPoint(&(ir.IntPoint(ip)));

         normal = 0.;
         fe->CalcDShape(ir.IntPoint(ip), dshape);
         for (int dof = 0; dof < fe->GetDof(); dof++)
         {
            dshape.GetRow(dof, gradi);
            gradi *= LevelSet(dofs[dof]);
            normal += gradi;
         }
         normal *= (-1. / normal.Norml2());

         DenseMatrix shapes;
         OrthoBasis3D(ir.IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasis; dof++)
         {
            Vector grad(Trafo.GetSpaceDim());
            shapes.GetRow(dof, grad);
            Mat(dof, ip) =  (grad * normal);
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasis);
      Vector temp2(ir.GetNPoints());
      DenseMatrixSVD SVD(Mat, 'A', 'A');
      SVD.Eval(Mat);
      SVD.LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasis; i++)
      {
         if (SVD.Singularvalue(i) > tol_1)
         {
            temp2(i) = temp(i) / SVD.Singularvalue(i);
         }
      }
      SVD.RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // scale the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::ComputeVolumeWeights3D(ElementTransformation& Tr,
                                                   const IntegrationRule* sir)
{
   Order++;
   ComputeFaceWeights(Tr);
   Order--;

   int elem = Tr.ElementNo;
   const Mesh* mesh = Tr.mesh;

   const Element* me = mesh->GetElement(elem);
   IsoparametricTransformation Trafo;
   mesh->GetElementTransformation(elem, &Trafo);

   Vector RHS(nBasisVolume);
   RHS = 0.;
   Vector ElemWeights(ir.GetNPoints());
   ElemWeights = 0.;

   // Does the element have a positive vertex?
   bool element_int = false;
   // Are all element vertices positive?
   bool interior = true;

   Array<int> verts;
   mesh->GetElementVertices(elem, verts);

   for (int face = 0; face < me->GetNFaces(); face++)
   {
      const int* vert = me->GetFaceVertices(face);
      Vector pointA(Trafo.GetSpaceDim());
      Vector pointB(Trafo.GetSpaceDim());
      Vector pointC(Trafo.GetSpaceDim());
      Vector pointD(Trafo.GetSpaceDim());
      for (int d = 0; d < Trafo.GetSpaceDim(); d++)
      {
         pointA(d) = (Trafo.mesh->GetVertex(verts[vert[0]]))[d];
         pointB(d) = (Trafo.mesh->GetVertex(verts[vert[1]]))[d];
         pointC(d) = (Trafo.mesh->GetVertex(verts[vert[2]]))[d];
         pointD(d) = (Trafo.mesh->GetVertex(verts[vert[3]]))[d];
      }

      IntegrationPoint ipA;
      Trafo.TransformBack(pointA, ipA);
      IntegrationPoint ipB;
      Trafo.TransformBack(pointB, ipB);
      IntegrationPoint ipC;
      Trafo.TransformBack(pointC, ipC);
      IntegrationPoint ipD;
      Trafo.TransformBack(pointD, ipD);

      if (LvlSet->Eval(Trafo, ipA) < -tol_1
          || LvlSet->Eval(Trafo, ipB) < -tol_1
          || LvlSet->Eval(Trafo, ipC) < -tol_1
          || LvlSet->Eval(Trafo, ipD) < -tol_1)
      {
         interior = false;
      }

      if (LvlSet->Eval(Trafo, ipA) > -tol_1
          || LvlSet->Eval(Trafo, ipB) > -tol_1
          || LvlSet->Eval(Trafo, ipC) > -tol_1
          || LvlSet->Eval(Trafo, ipD) > -tol_1)
      {
         element_int = true;
      }

      Array<int> faces;
      Array<int> cor;
      mesh->GetElementFaces(elem, faces, cor);

      IsoparametricTransformation Tr1, Tr2;
      FaceElementTransformations FTrans;
      Trafo.mesh->GetFaceElementTransformations(faces[face], FTrans, Tr1, Tr2);

      FTrans.SetIntPoint(&(FaceIP[0]));

      Vector normal(Trafo.GetDimension());
      normal = 0.;
      if (face == 0 || face == 5)
      {
         normal(2) = 1.;
      }
      if (face == 1 || face == 3)
      {
         normal(1) = 1.;
      }
      if (face == 2 || face == 4)
      {
         normal(0) = 1.;
      }
      if (face == 0 || face == 1 || face == 4)
      {
         normal *= -1.;
      }

      for (int ip = 0; ip < FaceIP.Size(); ip++)
      {
         DenseMatrix shape;
         Vector point(3);
         IntegrationPoint ipoint;
         FTrans.Transform(FaceIP[ip], point);
         Trafo.TransformBack(point, ipoint);
         BasisAD3D(ipoint, shape);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(Trafo.GetSpaceDim());
            shape.GetRow(dof, adiv);
            RHS(dof) += (adiv * normal) * FaceWeights(ip, faces[face]);
         }
      }
   }

   // If the element is intersected, integrate over the cut surface (using the
   // already computed rule) and solve the matrix for the weights.
   if (element_int && !interior)
   {
      H1_FECollection fec(lsOrder, 3);
      FiniteElementSpace fes(const_cast<Mesh*>(Tr.mesh), &fec);
      GridFunction LevelSet(&fes);
      LevelSet.ProjectCoefficient(*LvlSet);
      mesh->GetElementTransformation(elem, &Trafo);

      const FiniteElement* fe = fes.GetFE(elem);
      Vector normal(Trafo.GetDimension());
      Vector gradi(Trafo.GetDimension());
      DenseMatrix dshape(fe->GetDof(), Trafo.GetDimension());
      Array<int> dofs;
      fes.GetElementDofs(elem, dofs);

      // Integrate over the cut surface using the already computed rule.
      for (int ip = 0; ip < sir->GetNPoints(); ip++)
      {
         Trafo.SetIntPoint(&(sir->IntPoint(ip)));

         normal = 0.;
         fe->CalcDShape(sir->IntPoint(ip), dshape);
         for (int dof = 0; dof < fe->GetDof(); dof++)
         {
            dshape.GetRow(dof, gradi);
            gradi *= LevelSet(dofs[dof]);
            normal += gradi;
         }
         normal *= (-1. / normal.Norml2());

         DenseMatrix shapes;
         BasisAD3D(sir->IntPoint(ip), shapes);

         for (int dof = 0; dof < nBasisVolume; dof++)
         {
            Vector adiv(Trafo.GetSpaceDim());
            shapes.GetRow(dof, adiv);
            RHS(dof) +=  (adiv * normal) * sir->IntPoint(ip).weight;
         }
      }

      // solve the underdetermined linear system
      Vector temp(nBasisVolume);
      Vector temp2(ir.GetNPoints());
      VolumeSVD->LeftSingularvectors().MultTranspose(RHS, temp);
      temp2 = 0.;
      for (int i = 0; i < nBasisVolume; i++)
         if (VolumeSVD->Singularvalue(i) > tol_1)
         {
            temp2(i) = temp(i) / VolumeSVD->Singularvalue(i);
         }
      VolumeSVD->RightSingularvectors().MultTranspose(temp2, ElemWeights);
   }

   // scale the weights
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      IntegrationPoint& intp = ir.IntPoint(ip);
      intp.weight = ElemWeights(ip);
   }

   // Fully inside the subdomain -> standard integration.
   if (interior)
   {
      int qorder = 0;
      IntegrationRules irs(0, Quadrature1D::GaussLegendre);
      IntegrationRule ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      for (; ir2.GetNPoints() < ir.GetNPoints(); qorder++)
      {
         ir2 = irs.Get(Trafo.GetGeometryType(), qorder);
      }
      ir = ir2;
   }

   mesh->GetElementTransformation(elem, &Trafo);
}

void MomentFittingIntRules::DivFreeBasis2D(const IntegrationPoint& ip,
                                           DenseMatrix& shape)
{
   shape.SetSize(nBasis, 2);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   for (int c = 0; c <= Order; c++)
   {
      Vector a(2);
      a = 0.;
      a(1) = pow(X(0), (real_t)(c));

      Vector b(2);
      b = 0.;
      b(0) = pow(X(1), (real_t)(c));

      shape.SetRow(2 * c, a);
      shape.SetRow(2 * c + 1, b);
   }

   Poly_1D poly;
   int count = 2 * Order+ 2;
   for (int c = 1; c <= Order; c++)
   {
      const int* factorial = poly.Binom(c);
      for (int expo = c; expo > 0; expo--)
      {
         Vector a(2);
         a(0) = (real_t)(factorial[expo]) * pow(X(0), (real_t)(expo))
                *  pow(X(1), (real_t)(c - expo));
         a(1) = -1. * (real_t)(factorial[expo - 1])
                * pow(X(0), (real_t)(expo - 1))
                * pow(X(1), (real_t)(c - expo + 1));

         shape.SetRow(count, a);
         count++;
      }
   }
}

void MomentFittingIntRules::OrthoBasis2D(const IntegrationPoint& ip,
                                         DenseMatrix& shape)
{
   const IntegrationRule *ir_ = &IntRules.Get(Geometry::SQUARE, 2*Order+1);

   shape.SetSize(nBasis, 2);

   // evaluate basis in the point
   DenseMatrix preshape(nBasis, 2);
   DivFreeBasis2D(ip, shape);

   // evaluate basis for quadrature points
   DenseTensor shapeMFN(nBasis, 2, ir_->GetNPoints());
   for (int p = 0; p < ir_->GetNPoints(); p++)
   {
      DenseMatrix shapeN(nBasis, 2);
      DivFreeBasis2D(ir_->IntPoint(p), shapeN);
      for (int i = 0; i < nBasis; i++)
         for (int j = 0; j < 2; j++)
         {
            shapeMFN(i, j, p) = shapeN(i, j);
         }
   }

   // do modified Gram-Schmidt orthogonalization
   for (int count = 1; count < nBasis; count++)
   {
      mGSStep(shape, shapeMFN, count);
   }
}

void MomentFittingIntRules::OrthoBasis3D(const IntegrationPoint& ip,
                                         DenseMatrix& shape)
{
   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   DivFreeBasis::GetDivFree3DBasis(X, shape, Order);
}

void MomentFittingIntRules::mGSStep(DenseMatrix& shape, DenseTensor& shapeMFN,
                                    int step)
{
   const IntegrationRule *ir_ = &IntRules.Get(Geometry::SQUARE, 2*Order+1);

   for (int count = step; count < shape.Height(); count++)
   {
      real_t den = 0.;
      real_t num = 0.;

      for (int ip = 0; ip < ir_->GetNPoints(); ip++)
      {
         Vector u(2);
         Vector v(2);

         shapeMFN(ip).GetRow(count, u);
         shapeMFN(ip).GetRow(step - 1, v);

         den += v * v * ir_->IntPoint(ip).weight;
         num += u * v * ir_->IntPoint(ip).weight;
      }

      real_t coeff = num / den;

      Vector s(2);
      Vector t(2);
      shape.GetRow(step - 1, s);
      shape.GetRow(count, t);
      s *= coeff;
      t += s;
      shape.SetRow(count, t);

      for (int ip = 0; ip < ir_->GetNPoints(); ip++)
      {
         shapeMFN(ip).GetRow(step - 1, s);
         shapeMFN(ip).GetRow(count, t);
         s *= coeff;
         t += s;
         shapeMFN(ip).SetRow(count, t);
      }
   }
}

void MomentFittingIntRules::Basis2D(const IntegrationPoint& ip, Vector& shape)
{
   shape.SetSize(nBasisVolume);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   int count = 0;
   for (int c = 0; c <= Order; c++)
   {
      for (int expo = 0; expo <= c; expo++)
      {
         shape(count) = pow(X(0), (real_t)(expo))
                        * pow(X(1), (real_t)(c - expo));
         count++;
      }
   }
}

void MomentFittingIntRules::BasisAD2D(const IntegrationPoint& ip,
                                      DenseMatrix& shape)
{
   shape.SetSize(nBasisVolume, 2);

   Vector X(2);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;

   int count = 0;
   for (int c = 0; c <= Order; c++)
   {
      for (int expo = 0; expo <= c; expo++)
      {
         shape(count, 0) = .25 * pow(X(0), (real_t)(expo + 1))
                           * pow(X(1), (real_t)(c - expo))
                           / (real_t)(expo + 1);
         shape(count, 1) = .25 * pow(X(0), (real_t)(expo))
                           * pow(X(1), (real_t)(c - expo + 1))
                           / (real_t)(c - expo + 1);
         count++;
      }
   }
}

void MomentFittingIntRules::Basis3D(const IntegrationPoint& ip, Vector& shape)
{
   shape.SetSize(nBasisVolume);

   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   int count = 0;
   for (int c = 0; c <= Order; c++)
      for (int expo = 0; expo <= c; expo++)
         for (int expo2 = 0; expo2 <= c - expo; expo2++)
         {
            shape(count) = pow(X(0), (real_t)(expo))
                           * pow(X(1), (real_t)(expo2))
                           * pow(X(2), (real_t)(c - expo - expo2));
            count++;
         }
}

void MomentFittingIntRules::BasisAD3D(const IntegrationPoint& ip,
                                      DenseMatrix& shape)
{
   shape.SetSize(nBasisVolume, 3);

   Vector X(3);
   X(0) = -1. + 2. * ip.x;
   X(1) = -1. + 2. * ip.y;
   X(2) = -1. + 2. * ip.z;

   int count = 0;
   for (int c = 0; c <= Order; c++)
      for (int expo = 0; expo <= c; expo++)
         for (int expo2 = 0; expo2 <= c - expo; expo2++)
         {
            shape(count, 0) = pow(X(0), (real_t)(expo + 1))
                              * pow(X(1), (real_t)(expo2))
                              * pow(X(2), (real_t)(c - expo - expo2))
                              / (6. * (real_t)(expo + 1));
            shape(count, 1) = pow(X(0), (real_t)(expo))
                              * pow(X(1), (real_t)(expo2 + 1))
                              * pow(X(2), (real_t)(c - expo - expo2))
                              / (6. * (real_t)(expo2 + 1));;
            shape(count, 2) = pow(X(0), (real_t)(expo))
                              * pow(X(1), (real_t)(expo2))
                              * pow(X(2), (real_t)(c - expo - expo2 + 1))
                              / (6. * (real_t)(c - expo + expo2 + 1));;
            count++;
         }
}

void MomentFittingIntRules::Clear()
{
   dim = -1;
   nBasis = -1;
   nBasisVolume = -1;
   delete VolumeSVD;
   VolumeSVD = NULL;
   FaceIP.DeleteAll();
   FaceWeights = 0.;
   FaceWeightsComp = 0.;
}

void MomentFittingIntRules::SetOrder(int order)
{
   if (order != Order) { Clear(); }
   Order = order;
}

void MomentFittingIntRules::GetSurfaceIntegrationRule(ElementTransformation& Tr,
                                                      IntegrationRule& result)
{
   if (nBasis == -1 || dim != Tr.GetDimension())
   {
      Clear();
      InitSurface(Order, *LvlSet, lsOrder, Tr);
   }

   if (Tr.GetDimension() == 3)
   {
      FaceIP.DeleteAll();
      FaceWeights = 0.;
      FaceWeightsComp = 0.;
   }

   if (Tr.GetDimension() == 1)
   {
      ComputeSurfaceWeights1D(Tr);
   }
   else if (Tr.GetDimension() == 2)
   {
      ComputeSurfaceWeights2D(Tr);
   }
   else if (Tr.GetDimension() == 3)
   {
      ComputeSurfaceWeights3D(Tr);
   }

   result.SetSize(ir.GetNPoints());
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      result.IntPoint(ip).index = ip;
      IntegrationPoint &intp = result.IntPoint(ip);
      intp.x = ir.IntPoint(ip).x;
      intp.y = ir.IntPoint(ip).y;
      intp.z = ir.IntPoint(ip).z;
      intp.weight = ir.IntPoint(ip).weight;
   }
}

void MomentFittingIntRules::GetVolumeIntegrationRule(ElementTransformation& Tr,
                                                     IntegrationRule& result,
                                                     const IntegrationRule* sir)
{
   if (nBasis == -1 || nBasisVolume == -1 || dim != Tr.GetDimension())
   {
      Clear();
      InitVolume(Order, *LvlSet, lsOrder, Tr);
   }

   if (Tr.GetDimension() == 3)
   {
      FaceIP.DeleteAll();
      FaceWeights = 0.;
      FaceWeightsComp = 0.;
   }

   IntegrationRule SIR;

   if (Tr.GetDimension() == 1)
   {
      Clear();
      InitVolume(Order, *LvlSet, lsOrder, Tr);
   }
   else if (sir == NULL)
   {
      Order++;
      GetSurfaceIntegrationRule(Tr, SIR);
      Order--;
   }
   else if (sir->GetOrder() - 1 != ir.GetOrder())
   {
      Order++;
      GetSurfaceIntegrationRule(Tr, SIR);
      Order--;
   }
   else { SIR = *sir; }

   if (Tr.GetDimension() == 1)
   {
      ComputeVolumeWeights1D(Tr);
   }
   else if (Tr.GetDimension() == 2)
   {
      ComputeVolumeWeights2D(Tr, &SIR);
   }
   else if (Tr.GetDimension() == 3)
   {
      ComputeVolumeWeights3D(Tr, &SIR);
   }

   result.SetSize(ir.GetNPoints());
   for (int ip = 0; ip < ir.GetNPoints(); ip++)
   {
      result.IntPoint(ip).index = ip;
      IntegrationPoint &intp = result.IntPoint(ip);
      intp.x = ir.IntPoint(ip).x;
      intp.y = ir.IntPoint(ip).y;
      intp.z = ir.IntPoint(ip).z;
      intp.weight = ir.IntPoint(ip).weight;
   }
}

void MomentFittingIntRules::GetSurfaceWeights(ElementTransformation& Tr,
                                              const IntegrationRule &sir,
                                              Vector &weights)
{
   if (nBasis == -1 || dim != Tr.GetDimension())
   {
      Clear();
      InitSurface(Order, *LvlSet, lsOrder, Tr);
   }

   weights.SetSize(sir.GetNPoints());
   weights = 0.0;

   bool computeweights = false;
   for (int ip = 0; ip < sir.GetNPoints(); ip++)
   {
      if (sir.IntPoint(ip).weight != 0.)
      {
         computeweights = true;
      }
   }

   if (Tr.GetDimension() > 1 && computeweights)
   {
      int elem = Tr.ElementNo;
      const Mesh* mesh = Tr.mesh;
      H1_FECollection fec(lsOrder, Tr.GetDimension());
      FiniteElementSpace fes(const_cast<Mesh*>(Tr.mesh), &fec);
      GridFunction LevelSet(&fes);
      LevelSet.ProjectCoefficient(*LvlSet);

      IsoparametricTransformation Trafo;
      mesh->GetElementTransformation(elem, &Trafo);

      const FiniteElement* fe = fes.GetFE(elem);
      Vector normal(Tr.GetDimension());
      Vector normal2(Tr.GetSpaceDim());
      Vector gradi(Tr.GetDimension());
      DenseMatrix dshape(fe->GetDof(), Tr.GetDimension());
      Array<int> dofs;
      fes.GetElementDofs(elem, dofs);

      for (int ip = 0; ip < sir.GetNPoints(); ip++)
      {
         Trafo.SetIntPoint(&(sir.IntPoint(ip)));
         LevelSet.GetGradient(Trafo, normal2);
         real_t normphys = normal2.Norml2();

         normal = 0.;
         fe->CalcDShape(sir.IntPoint(ip), dshape);
         for (int dof = 0; dof < fe->GetDof(); dof++)
         {
            dshape.GetRow(dof, gradi);
            gradi *= LevelSet(dofs[dof]);
            normal += gradi;
         }
         real_t normref = normal.Norml2();
         normal *= (-1. / normal.Norml2());

         weights(ip) = normphys / normref;
      }
   }
}

#endif // MFEM_USE_LAPACK

// ---------------------------------------------------------------------------
// SimplexCutIntegrationRules
// ---------------------------------------------------------------------------

namespace
{

/// A triangle in the element's reference coordinates.
struct CutTri
{
   real_t x[3], y[3];
};

real_t CutBinom(int n, int k)
{
   real_t r = 1.0;
   for (int i = 1; i <= k; i++) { r = r * (n - k + i) / i; }
   return r;
}

/// phi - threshold on the reference triangle, from an element's dofs.
class CutLevelSet
{
   const FiniteElement &fe;
   const Vector &dofs;
   const real_t thr;
   mutable Vector shape;
   mutable DenseMatrix dshape;
   // The Bernstein bases of degree p at the principal lattices of a triangle
   // and of a segment, factored. In barycentric coordinates they are the
   // same on every (sub-)triangle and (sub-)interval, so they are factored
   // here once rather than at every certificate and every isolation step.
   DenseMatrixInverse tri_inv, seg_inv;
public:
   real_t ztol;   ///< |phi| below this is zero
   real_t ntol;   ///< |phi| below this has no reliable sign (round-off)
   CutLevelSet(const FiniteElement &fe_, const Vector &dofs_, real_t thr_)
      : fe(fe_), dofs(dofs_), thr(thr_), shape(fe_.GetDof()),
        dshape(fe_.GetDof(), 2)
   {
      real_t scale = std::abs(thr);
      for (int i = 0; i < dofs.Size(); i++)
      {
         scale = std::max(scale, std::abs(dofs(i)));
      }
      ztol = 64 * std::numeric_limits<real_t>::epsilon() * scale;
      ntol = 4 * std::numeric_limits<real_t>::epsilon() * scale;

      const int p = Degree();
      const int n = (p + 1) * (p + 2) / 2;
      DenseMatrix M(n, n);
      int a = 0;
      for (int i = 0; i <= p; i++)
      {
         for (int j = 0; i + j <= p; j++, a++)
         {
            const int k = p - i - j;
            const real_t l0 = real_t(i) / p, l1 = real_t(j) / p,
                         l2 = real_t(k) / p;
            int b = 0;
            for (int ii = 0; ii <= p; ii++)
            {
               for (int jj = 0; ii + jj <= p; jj++, b++)
               {
                  const int kk = p - ii - jj;
                  M(a, b) = CutBinom(p, ii) * CutBinom(p - ii, jj)
                            * std::pow(l0, ii) * std::pow(l1, jj)
                            * std::pow(l2, kk);
               }
            }
         }
      }
      tri_inv.Factor(M);
      DenseMatrix S(p + 1, p + 1);
      for (int r = 0; r <= p; r++)
      {
         const real_t s = real_t(r) / p;
         for (int b = 0; b <= p; b++)
         {
            S(r, b) = CutBinom(p, b) * std::pow(s, b) * std::pow(1 - s, p - b);
         }
      }
      seg_inv.Factor(S);
   }
   int Degree() const { return std::max(fe.GetOrder(), 1); }
   /// Bernstein coefficients from values at the triangle's principal lattice
   /// of degree Degree(), ordered as CutBernsteinTri() samples them.
   void TriBernstein(const Vector &v, Vector &c) const { tri_inv.Mult(v, c); }
   /// Bernstein coefficients from values at s = a / Degree() on a segment.
   void SegBernstein(const Vector &v, Vector &c) const { seg_inv.Mult(v, c); }
   real_t operator()(real_t x, real_t y) const
   {
      IntegrationPoint ip;
      ip.Set2(x, y);
      fe.CalcShape(ip, shape);
      return (shape * dofs) - thr;
   }
   void Grad(real_t x, real_t y, real_t g[2]) const
   {
      IntegrationPoint ip;
      ip.Set2(x, y);
      fe.CalcDShape(ip, dshape);
      g[0] = g[1] = 0.0;
      for (int i = 0; i < dofs.Size(); i++)
      {
         g[0] += dshape(i, 0) * dofs(i);
         g[1] += dshape(i, 1) * dofs(i);
      }
   }
};

/** The Bernstein coefficients of degree ls.Degree() on @a t of a function
    @a g(x, y) that is a polynomial of at most that degree: values at the
    principal lattice, solved against the Bernstein basis there. */
template <typename G>
void CutBernsteinTri(const CutLevelSet &ls, const CutTri &t, G &&g, Vector &c)
{
   const int p = ls.Degree();
   const int n = (p + 1) * (p + 2) / 2;
   Vector v(n);
   int a = 0;
   for (int i = 0; i <= p; i++)
   {
      for (int j = 0; i + j <= p; j++, a++)
      {
         const int k = p - i - j;
         const real_t l0 = real_t(i) / p, l1 = real_t(j) / p, l2 = real_t(k) / p;
         v(a) = g(l0 * t.x[0] + l1 * t.x[1] + l2 * t.x[2],
                  l0 * t.y[0] + l1 * t.y[1] + l2 * t.y[2]);
      }
   }
   c.SetSize(n);
   ls.TriBernstein(v, c);
}

/// The Bernstein coefficients of @a ls itself on @a t.
void CutBernsteinTri(const CutLevelSet &ls, const CutTri &t, Vector &c)
{
   CutBernsteinTri(ls, t, ls, c);
}

/// +1 or -1 where the Bernstein coefficients certify a sign on @a t, else 0.
int CutCertify(const CutLevelSet &ls, const CutTri &t)
{
   Vector c;
   CutBernsteinTri(ls, t, c);
   bool pos = true, neg = true;
   for (int i = 0; i < c.Size(); i++)
   {
      if (!(c(i) > ls.ztol)) { pos = false; }
      if (!(c(i) < -ls.ztol)) { neg = false; }
   }
   return pos ? 1 : neg ? -1 : 0;
}

void CutSubdivide(const CutTri &t, CutTri ch[4])
{
   const real_t h = 0.5;
   const real_t mx[3] = {h * (t.x[0] + t.x[1]), h * (t.x[1] + t.x[2]),
                         h * (t.x[2] + t.x[0])
                        };
   const real_t my[3] = {h * (t.y[0] + t.y[1]), h * (t.y[1] + t.y[2]),
                         h * (t.y[2] + t.y[0])
                        };
   ch[0] = {{t.x[0], mx[0], mx[2]}, {t.y[0], my[0], my[2]}};
   ch[1] = {{mx[0], t.x[1], mx[1]}, {my[0], t.y[1], my[1]}};
   ch[2] = {{mx[2], mx[1], t.x[2]}, {my[2], my[1], t.y[2]}};
   ch[3] = {{mx[0], mx[1], mx[2]}, {my[0], my[1], my[2]}};
}

/// The whole of @a t into @a rule, at the triangle rule of @a order.
void CutAddTriangle(const CutTri &t, int order, IntegrationRule &rule)
{
   const IntegrationRule &ir = IntRules.Get(Geometry::TRIANGLE, order);
   const real_t det = std::abs((t.x[1] - t.x[0]) * (t.y[2] - t.y[0])
                               - (t.x[2] - t.x[0]) * (t.y[1] - t.y[0]));
   for (int q = 0; q < ir.GetNPoints(); q++)
   {
      const IntegrationPoint &r = ir.IntPoint(q);
      IntegrationPoint ip;
      ip.x = t.x[0] + r.x * (t.x[1] - t.x[0]) + r.y * (t.x[2] - t.x[0]);
      ip.y = t.y[0] + r.x * (t.y[1] - t.y[0]) + r.y * (t.y[2] - t.y[0]);
      ip.weight = r.weight * det;
      rule.Append(ip);
   }
}

/** The roots of @a ls along the open segment from (ax,ay) to (bx,by), by
    1-D Bernstein isolation and bisection. A root of even multiplicity
    (a touch) is no crossing and is not among @a roots; if @a touches is
    given, a touch away from the ends is reported there, at the root of the
    derivative along the edge. A cluster narrower than 1e-10 of the edge (64 epsilon in
    single) counts once if the sign changes across it. Returns false only if
    the isolation runs away. Parameters run from (ax,ay) at 0 to (bx,by) at
    1. */
bool CutEdgeRoots(const CutLevelSet &ls, real_t ax, real_t ay, real_t bx,
                  real_t by, std::vector<real_t> &roots,
                  std::vector<real_t> *touches = nullptr)
{
   const int p = ls.Degree();
   auto g = [&](real_t t) { return ls(ax + t * (bx - ax), ay + t * (by - ay)); };
   auto dg = [&](real_t t)
   {
      real_t gr[2];
      ls.Grad(ax + t * (bx - ax), ay + t * (by - ay), gr);
      return gr[0] * (bx - ax) + gr[1] * (by - ay);
   };
   // The parameter tolerances are fixed in double and floored at a few
   // epsilon in single, where 1 - 1e-9 is 1.
   constexpr real_t eps = std::numeric_limits<real_t>::epsilon();
   const real_t wmin = std::max(real_t(1e-10), 64 * eps);  // narrowest interval
   const real_t tend = std::max(real_t(1e-6), 64 * eps);   // a touch's margin
   const real_t bis = std::max(real_t(1e-15), 2 * eps);    // bisection width
   // Stay off the endpoints: a zero there is a vertex zero, handled apart.
   const real_t eta = std::max(real_t(1e-9), 8 * eps);
   std::vector<std::pair<real_t, real_t>> todo = {{eta, 1.0 - eta}};
   int guard = 0;
   Vector v(p + 1), c(p + 1);
   while (!todo.empty())
   {
      if (++guard > 4096) { return false; }
      const auto iv = todo.back();
      todo.pop_back();
      const real_t t0 = iv.first, t1 = iv.second;
      for (int a = 0; a <= p; a++)
      {
         const real_t s = real_t(a) / p;
         v(a) = g(t0 + s * (t1 - t0));
      }
      ls.SegBernstein(v, c);
      int changes = 0, zeros = 0;
      for (int b = 0; b <= p; b++)
      {
         if (std::abs(c(b)) <= ls.ztol) { zeros++; continue; }
         if (b > 0 && std::abs(c(b - 1)) > ls.ztol && (c(b) > 0) != (c(b - 1) > 0))
         {
            changes++;
         }
      }
      if (zeros == 0 && changes == 0) { continue; }
      const real_t g0 = v(0), g1 = v(p);
      if (zeros == p + 1)
      {
         // phi is below ztol along the whole interval, as it is within
         // sqrt(ztol) of a double root: nothing is resolvable inside, and only
         // a sign change across it is a crossing -- between values whose sign
         // is not round-off, as it is next to a vertex zero.
         if (std::abs(g0) > ls.ntol && std::abs(g1) > ls.ntol &&
             (g0 > 0) != (g1 > 0))
         {
            roots.push_back(0.5 * (t0 + t1));
         }
         else if (touches)
         {
            // A touch is where phi is extremal along the edge. The band
            // |phi| <= ztol about it is ~sqrt(ztol) wide (1e-3 of the edge in
            // single), so its midpoint is no place to split; the root of the
            // tangential derivative is, and is found to round-off. An
            // interval on the band's flank, where the derivative keeps its
            // sign, holds no touch.
            const real_t d0 = dg(t0), d1 = dg(t1);
            if ((d0 > 0 && d1 < 0) || (d0 < 0 && d1 > 0))
            {
               real_t lo = t0, hi = t1;
               for (int it = 0; it < 200 && hi - lo > bis; it++)
               {
                  const real_t mid = 0.5 * (lo + hi), dm = dg(mid);
                  if ((dm > 0) == (d0 > 0)) { lo = mid; }
                  else { hi = mid; }
               }
               const real_t tm = 0.5 * (lo + hi);
               if (tm > tend && tm < 1 - tend &&
                   (touches->empty() || tm - touches->back() > tend))
               {
                  touches->push_back(tm);
               }
            }
         }
         continue;
      }
      if (zeros == 0 && changes == 1 && std::abs(g0) > ls.ztol &&
          std::abs(g1) > ls.ztol && (g0 > 0) != (g1 > 0))
      {
         real_t lo = t0, hi = t1, glo = g0;
         for (int it = 0; it < 200 && hi - lo > bis; it++)
         {
            const real_t mid = 0.5 * (lo + hi), gm = g(mid);
            if ((gm > 0) == (glo > 0)) { lo = mid; glo = gm; }
            else { hi = mid; }
         }
         roots.push_back(0.5 * (lo + hi));
         continue;
      }
      if (t1 - t0 < wmin)
      {
         // Not isolated at this width: a root of even multiplicity (the
         // curve touching the edge, or a vertex zero tangent to it) or a
         // cluster. Only a sign change across the interval is a crossing;
         // a touch bounds nothing, and treating the edge as uncut keeps the
         // triangle simple where the curve is a graph over its chord.
         if (std::abs(g0) > ls.ztol && std::abs(g1) > ls.ztol &&
             (g0 > 0) != (g1 > 0))
         {
            roots.push_back(0.5 * (t0 + t1));
         }
         continue;
      }
      const real_t tm = 0.5 * (t0 + t1);
      todo.push_back({tm, t1});
      todo.push_back({t0, tm});
   }
   std::sort(roots.begin(), roots.end());
   return true;
}

/** A piece of a cut triangle: x(u,v) on the unit square, either collapsed onto
    an apex (Duffy, @a duffy) or blended between a straight segment and the
    curve. */
struct CutPiece
{
   bool duffy;
   real_t ax, ay, bx, by;   // apex (duffy), or the segment's two ends
};

} // anonymous namespace

SimplexCutIntegrationRules::SimplexCutIntegrationRules(int order,
                                                       Coefficient &lvlset,
                                                       int lsO,
                                                       int interface_order,
                                                       int max_depth,
                                                       real_t resolution_)
   : CutIntegrationRules(order, lvlset, lsO), ifc_order(interface_order),
     depth(max_depth), resolution(resolution_), no_lvlset(0.0)
{
   MFEM_VERIFY(interface_order >= 1 && max_depth >= 0, "Invalid input");
}

SimplexCutIntegrationRules::SimplexCutIntegrationRules(int order,
                                                       int interface_order,
                                                       int max_depth,
                                                       real_t resolution_)
   : CutIntegrationRules(order, no_lvlset, 2), ifc_order(interface_order),
     depth(max_depth), resolution(resolution_), no_lvlset(0.0)
{
   MFEM_VERIFY(interface_order >= 1 && max_depth >= 0, "Invalid input");
}

SimplexCutIntegrationRules::Region
SimplexCutIntegrationRules::Classify(const FiniteElement &fe,
                                     const Vector &dofs,
                                     real_t threshold) const
{
   MFEM_VERIFY(fe.GetGeomType() == Geometry::TRIANGLE,
               "SimplexCutIntegrationRules: triangles only");
   const CutLevelSet ls(fe, dofs, threshold);
   bool seen_pos = false, seen_neg = false;
   std::vector<std::pair<CutTri, int>> todo = {{{{0, 1, 0}, {0, 0, 1}}, 0}};
   while (!todo.empty())
   {
      const auto item = todo.back();
      todo.pop_back();
      const int s = CutCertify(ls, item.first);
      if (s > 0) { seen_pos = true; }
      else if (s < 0) { seen_neg = true; }
      else if (item.second >= depth) { return Region::Cut; }
      else
      {
         // Two vertices of strictly opposite sign prove a cut outright.
         const CutTri &t = item.first;
         for (int i = 0; i < 3; i++)
         {
            const real_t f = ls(t.x[i], t.y[i]);
            if (f > ls.ztol) { seen_pos = true; }
            else if (f < -ls.ztol) { seen_neg = true; }
         }
         if (seen_pos && seen_neg) { return Region::Cut; }
         CutTri ch[4];
         CutSubdivide(item.first, ch);
         for (int k = 0; k < 4; k++) { todo.push_back({ch[k], item.second + 1}); }
      }
      if (seen_pos && seen_neg) { return Region::Cut; }
   }
   return seen_pos ? Region::Inside : Region::Outside;
}

void SimplexCutIntegrationRules::GetRules(const FiniteElement &fe,
                                          const Vector &dofs, real_t threshold,
                                          IntegrationRule &inside,
                                          IntegrationRule &outside,
                                          IntegrationRule &surface) const
{
   MFEM_VERIFY(fe.GetGeomType() == Geometry::TRIANGLE,
               "SimplexCutIntegrationRules: triangles only");
   inside.SetSize(0);
   outside.SetSize(0);
   surface.SetSize(0);
   const CutLevelSet ls(fe, dofs, threshold);
   const int m = ifc_order;
   H1_SegmentElement seg(m, BasisType::GaussLobatto);
   const IntegrationRule &seg_nodes = seg.GetNodes();
   Vector sshape(m + 1);
   DenseMatrix sdshape(m + 1, 1);
   // Gauss rules on the square's two directions, exact for the pulled-back
   // integrand of a degree-Order polynomial: degree Order*m + 2m - 1 along the
   // curve, Order + 1 across it (both maps are degree m along, 1 across).
   const IntegrationRule &ir_u = IntRules.Get(Geometry::SEGMENT,
                                              Order * m + 2 * m - 1);
   const IntegrationRule &ir_v = IntRules.Get(Geometry::SEGMENT, Order + 1);
   const IntegrationRule &ir_s = IntRules.Get(Geometry::SEGMENT,
                                              Order * m + 2 * m);
   // bisection width along a normal: 1e-15 in double, 2 epsilon in single
   const real_t bis = std::max(real_t(1e-15),
                               2 * std::numeric_limits<real_t>::epsilon());

   // Try t as a simple cut triangle; true and the rules appended if it is.
   // At the last level (@a last) the certificate below is not asked for: a
   // triangle that would have been accepted without it keeps its traced
   // rule, which is better than the whole-triangle fallback.
   auto simple = [&](const CutTri &t, bool last) -> bool
   {
      real_t f[3];
      bool z[3];
      for (int i = 0; i < 3; i++)
      {
         f[i] = ls(t.x[i], t.y[i]);
         z[i] = std::abs(f[i]) <= ls.ztol;
      }
      const int nz = int(z[0]) + int(z[1]) + int(z[2]);
      // Edge i joins vertices i and i+1.
      std::vector<real_t> r[3];
      for (int e = 0; e < 3; e++)
      {
         const int a = e, b = (e + 1) % 3;
         if (!CutEdgeRoots(ls, t.x[a], t.y[a], t.x[b], t.y[b], r[e])) { return false; }
      }
      real_t P0[2], P1[2];
      std::vector<CutPiece> pieces;
      auto on_edge = [&](int e, real_t s, real_t P[2])
      {
         const int a = e, b = (e + 1) % 3;
         P[0] = t.x[a] + s * (t.x[b] - t.x[a]);
         P[1] = t.y[a] + s * (t.y[b] - t.y[a]);
      };
      if (nz == 0)
      {
         int ne[3], cnt = 0;
         for (int e = 0; e < 3; e++)
         {
            if (r[e].size() > 1) { return false; }
            if (r[e].size() == 1) { ne[cnt++] = e; }
         }
         if (cnt != 2) { return false; }
         // The apex is the vertex the two cut edges share.
         const int ea = ne[0], eb = ne[1];
         const int apex = (eb == (ea + 1) % 3) ? eb : ea;
         // Order the curve from the cut on the edge leaving the apex
         // backwards to the one leaving it forwards.
         const int e_in = (apex + 2) % 3, e_out = apex;   // edges into/out of apex
         on_edge(e_in, r[e_in][0], P0);
         on_edge(e_out, r[e_out][0], P1);
         const int wa = (apex + 2) % 3, wb = (apex + 1) % 3;
         pieces.push_back({true, t.x[apex], t.y[apex], 0, 0});
         pieces.push_back({false, t.x[wa], t.y[wa], t.x[wb], t.y[wb]});
      }
      else if (nz == 1)
      {
         const int v = z[0] ? 0 : z[1] ? 1 : 2;
         const int opp = (v + 1) % 3;   // the edge opposite v joins v+1, v+2
         if (r[opp].size() != 1 || !r[v].empty() || !r[(v + 2) % 3].empty())
         {
            return false;
         }
         const int w1 = (v + 1) % 3, w2 = (v + 2) % 3;
         if ((f[w1] > 0) == (f[w2] > 0)) { return false; }
         P0[0] = t.x[v];
         P0[1] = t.y[v];
         on_edge(opp, r[opp][0], P1);
         pieces.push_back({true, t.x[w1], t.y[w1], 0, 0});
         pieces.push_back({true, t.x[w2], t.y[w2], 0, 0});
      }
      else if (nz == 2)
      {
         for (int e = 0; e < 3; e++) { if (!r[e].empty()) { return false; } }
         const int c = !z[0] ? 0 : !z[1] ? 1 : 2;
         const int a = (c + 1) % 3, b = (c + 2) % 3;
         // The zero set along edge a-b itself is no cut through the triangle.
         const real_t fm = ls(0.5 * (t.x[a] + t.x[b]), 0.5 * (t.y[a] + t.y[b]));
         if (std::abs(fm) <= ls.ztol)
         {
            CutAddTriangle(t, Order, f[c] > 0 ? inside : outside);
            return true;
         }
         P0[0] = t.x[a];
         P0[1] = t.y[a];
         P1[0] = t.x[b];
         P1[1] = t.y[b];
         pieces.push_back({true, t.x[c], t.y[c], 0, 0});
         pieces.push_back({false, t.x[a], t.y[a], t.x[b], t.y[b]});
      }
      else { return false; }

      // The interface element: its nodes at the segment element's node
      // parameters, interior ones by a root search along the chord's normal,
      // inside t.
      const real_t dx = P1[0] - P0[0], dy = P1[1] - P0[1];
      const real_t len = std::sqrt(dx * dx + dy * dy);
      if (len <= 0) { return false; }
      const real_t nx = -dy / len, ny = dx / len;
      // The crossings and the node searches below see the zero set only on
      // t's edges and on m - 1 normals to the chord. A second component
      // inside t (an island beside the cut), or an arc that bulges back
      // over its chord's ends, is invisible to both: certify that phi is
      // strictly monotone along the chord's normal on all of t, from the
      // Bernstein coefficients of grad(phi).n there (a polynomial of degree
      // p - 1, exactly representable in degree p). Then every normal line
      // meets the zero set at most once, and the zero set inside t is one
      // arc from P0 to P1, a graph over the chord.
      if (!last)
      {
         Vector c;
         CutBernsteinTri(ls, t, [&](real_t x, real_t y)
         {
            real_t g[2];
            ls.Grad(x, y, g);
            return g[0] * nx + g[1] * ny;
         }, c);
         const real_t dtol = 64 * std::numeric_limits<real_t>::epsilon()
                             * c.Normlinf();
         bool pos = true, neg = true;
         for (int i = 0; i < c.Size(); i++)
         {
            if (!(c(i) > dtol)) { pos = false; }
            if (!(c(i) < -dtol)) { neg = false; }
         }
         if (!pos && !neg) { return false; }
      }
      DenseMatrix C(2, m + 1);
      for (int k = 0; k <= m; k++)
      {
         const real_t s = seg_nodes.IntPoint(k).x;
         const real_t qx = P0[0] + s * dx, qy = P0[1] + s * dy;
         if (k == 0) { C(0, k) = P0[0]; C(1, k) = P0[1]; continue; }
         if (k == 1) { C(0, k) = P1[0]; C(1, k) = P1[1]; continue; }
         // The line q + tau n against t's three edges: the range inside.
         real_t lo = -1e30, hi = 1e30;
         for (int e = 0; e < 3; e++)
         {
            const int a = e, b = (e + 1) % 3, o = (e + 2) % 3;
            // inward normal of edge a-b
            real_t ex = t.x[b] - t.x[a], ey = t.y[b] - t.y[a];
            real_t inx = -ey, iny = ex;
            if (inx * (t.x[o] - t.x[a]) + iny * (t.y[o] - t.y[a]) < 0)
            {
               inx = -inx;
               iny = -iny;
            }
            const real_t d0 = inx * (qx - t.x[a]) + iny * (qy - t.y[a]);
            const real_t dn = inx * nx + iny * ny;
            if (std::abs(dn) < 1e-300) { if (d0 < 0) { return false; } continue; }
            const real_t tau = -d0 / dn;
            if (dn > 0) { lo = std::max(lo, tau); }
            else { hi = std::min(hi, tau); }
         }
         if (!(lo < hi)) { return false; }
         auto gl = [&](real_t tau) { return ls(qx + tau * nx, qy + tau * ny); };
         const real_t g0 = gl(0.0), glo = gl(lo), ghi = gl(hi);
         real_t a0, a1, ga;
         const bool left = (glo > 0) != (g0 > 0), right = (ghi > 0) != (g0 > 0);
         if (std::abs(g0) <= ls.ztol) { a0 = a1 = 0.0; ga = g0; }
         else if (left && !right) { a0 = lo; a1 = 0.0; ga = glo; }
         else if (right && !left) { a0 = 0.0; a1 = hi; ga = g0; }
         else { return false; }
         for (int it = 0; it < 200 && a1 - a0 > bis; it++)
         {
            const real_t mid = 0.5 * (a0 + a1), gm = gl(mid);
            if ((gm > 0) == (ga > 0)) { a0 = mid; ga = gm; }
            else { a1 = mid; }
         }
         const real_t tau = 0.5 * (a0 + a1);
         C(0, k) = qx + tau * nx;
         C(1, k) = qy + tau * ny;
      }
      auto curve = [&](real_t u, real_t c[2], real_t dc[2])
      {
         IntegrationPoint ip;
         ip.x = u;
         seg.CalcShape(ip, sshape);
         seg.CalcDShape(ip, sdshape);
         c[0] = c[1] = dc[0] = dc[1] = 0.0;
         for (int k = 0; k <= m; k++)
         {
            c[0] += C(0, k) * sshape(k);
            c[1] += C(1, k) * sshape(k);
            dc[0] += C(0, k) * sdshape(k, 0);
            dc[1] += C(1, k) * sdshape(k, 0);
         }
      };

      // The optional a-posteriori check: the interface element's distance
      // from the zero set, |phi| / |grad phi| to first order, at the surface
      // rule's points, against the caller's resolution (reference length).
      if (!last && resolution > 0)
      {
         for (int is = 0; is < ir_s.GetNPoints(); is++)
         {
            real_t c[2], dc[2], g[2];
            curve(ir_s.IntPoint(is).x, c, dc);
            ls.Grad(c[0], c[1], g);
            const real_t f = std::abs(ls(c[0], c[1]));
            if (f <= ls.ztol) { continue; }
            const real_t dist = f / std::sqrt(g[0] * g[0] + g[1] * g[1]);
            if (!(dist <= resolution)) { return false; }
         }
      }

      // Each piece's points, checked for a map of one sign before anything is
      // appended.
      std::vector<IntegrationRule> prules(pieces.size());
      std::vector<int> pside(pieces.size());
      for (size_t q = 0; q < pieces.size(); q++)
      {
         const CutPiece &pc = pieces[q];
         int sgn = 0;
         for (int iu = 0; iu < ir_u.GetNPoints(); iu++)
         {
            const IntegrationPoint &pu = ir_u.IntPoint(iu);
            real_t c[2], dc[2];
            curve(pu.x, c, dc);
            for (int iv = 0; iv < ir_v.GetNPoints(); iv++)
            {
               const IntegrationPoint &pv = ir_v.IntPoint(iv);
               const real_t v = pv.x, u = pu.x;
               real_t X, Y, xu, yu, xv, yv;
               if (pc.duffy)
               {
                  X = pc.ax + v * (c[0] - pc.ax);
                  Y = pc.ay + v * (c[1] - pc.ay);
                  xu = v * dc[0];
                  yu = v * dc[1];
                  xv = c[0] - pc.ax;
                  yv = c[1] - pc.ay;
               }
               else
               {
                  const real_t sx = (1 - u) * pc.ax + u * pc.bx;
                  const real_t sy = (1 - u) * pc.ay + u * pc.by;
                  X = (1 - v) * sx + v * c[0];
                  Y = (1 - v) * sy + v * c[1];
                  xu = (1 - v) * (pc.bx - pc.ax) + v * dc[0];
                  yu = (1 - v) * (pc.by - pc.ay) + v * dc[1];
                  xv = c[0] - sx;
                  yv = c[1] - sy;
               }
               const real_t det = xu * yv - xv * yu;
               const int s = (det > 0) ? 1 : (det < 0) ? -1 : 0;
               if (s == 0 || (sgn != 0 && s != sgn)) { return false; }
               sgn = s;
               IntegrationPoint ip;
               ip.x = X;
               ip.y = Y;
               ip.weight = pu.weight * pv.weight * std::abs(det);
               prules[q].Append(ip);
            }
         }
         // The side: phi at the piece's middle.
         real_t c[2], dc[2];
         curve(0.5, c, dc);
         real_t X, Y;
         if (pc.duffy)
         {
            X = pc.ax + 0.5 * (c[0] - pc.ax);
            Y = pc.ay + 0.5 * (c[1] - pc.ay);
         }
         else
         {
            X = 0.5 * (0.5 * (pc.ax + pc.bx) + c[0]);
            Y = 0.5 * (0.5 * (pc.ay + pc.by) + c[1]);
         }
         const real_t fmid = ls(X, Y);
         if (std::abs(fmid) <= ls.ztol) { return false; }
         pside[q] = (fmid > 0) ? 1 : -1;
      }
      if (pieces.size() == 2 && pside[0] == pside[1]) { return false; }
      for (size_t q = 0; q < pieces.size(); q++)
      {
         IntegrationRule &dst = (pside[q] > 0) ? inside : outside;
         for (int i = 0; i < prules[q].GetNPoints(); i++)
         {
            dst.Append(prules[q].IntPoint(i));
         }
      }
      for (int is = 0; is < ir_s.GetNPoints(); is++)
      {
         const IntegrationPoint &ps = ir_s.IntPoint(is);
         real_t c[2], dc[2];
         curve(ps.x, c, dc);
         IntegrationPoint ip;
         ip.x = c[0];
         ip.y = c[1];
         ip.weight = ps.weight * std::sqrt(dc[0] * dc[0] + dc[1] * dc[1]);
         surface.Append(ip);
      }
      return true;
   };

   std::vector<std::pair<CutTri, int>> todo = {{{{0, 1, 0}, {0, 0, 1}}, 0}};
   while (!todo.empty())
   {
      const auto item = todo.back();
      todo.pop_back();
      const CutTri &t = item.first;
      const int s = CutCertify(ls, t);
      if (s != 0)
      {
         CutAddTriangle(t, Order, s > 0 ? inside : outside);
         continue;
      }
      const bool last = item.second >= depth;
      if (simple(t, last)) { continue; }
      if (!last)
      {
         // A curve touching an edge pinches the region beside it to a
         // point. Subdivision resolves that only once the curve is flat on
         // the scale of the triangle -- and in single precision the band
         // |phi| <= ztol about a touch is ~sqrt(eps) of the edge, which
         // swallows the deep triangles where that would happen. So split at
         // the touch where it is first seen: it becomes a vertex zero of
         // both halves.
         bool split = false;
         for (int e = 0; e < 3 && !split; e++)
         {
            const int a = e, b = (e + 1) % 3, o = (e + 2) % 3;
            std::vector<real_t> r, tch;
            if (!CutEdgeRoots(ls, t.x[a], t.y[a], t.x[b], t.y[b], r, &tch) ||
                tch.empty())
            {
               continue;
            }
            const real_t px = t.x[a] + tch[0] * (t.x[b] - t.x[a]);
            const real_t py = t.y[a] + tch[0] * (t.y[b] - t.y[a]);
            const CutTri h1 = {{t.x[a], px, t.x[o]}, {t.y[a], py, t.y[o]}};
            const CutTri h2 = {{px, t.x[b], t.x[o]}, {py, t.y[b], t.y[o]}};
            todo.push_back({h1, item.second + 1});
            todo.push_back({h2, item.second + 1});
            split = true;
         }
         if (split) { continue; }
         CutTri ch[4];
         CutSubdivide(t, ch);
         for (int k = 0; k < 4; k++) { todo.push_back({ch[k], item.second + 1}); }
         continue;
      }
      // Not certified and not simple at the last level: whole, by its
      // centroid's side -- or, where the centroid is itself a zero (a
      // tangency through it), by the sign of phi's mean over the triangle,
      // which is the mean of its Bernstein coefficients.
      real_t fc = ls((t.x[0] + t.x[1] + t.x[2]) / 3,
                     (t.y[0] + t.y[1] + t.y[2]) / 3);
      if (std::abs(fc) <= ls.ztol)
      {
         Vector c;
         CutBernsteinTri(ls, t, c);
         fc = c.Sum();
      }
      CutAddTriangle(t, Order, fc > 0 ? inside : outside);
   }
}

void SimplexCutIntegrationRules::Project(ElementTransformation &Tr,
                                         Vector &dofs) const
{
   MFEM_VERIFY(Tr.GetGeometryType() == Geometry::TRIANGLE,
               "SimplexCutIntegrationRules: triangles only");
   H1_TriangleElement fe(lsOrder);
   dofs.SetSize(fe.GetDof()); // Project() writes into it unsized
   fe.Project(*LvlSet, Tr, dofs);
}

void SimplexCutIntegrationRules::GetSurfaceIntegrationRule(
   ElementTransformation &Tr, IntegrationRule &result)
{
   Vector dofs;
   Project(Tr, dofs);
   H1_TriangleElement fe(lsOrder);
   IntegrationRule in, out;
   GetRules(fe, dofs, 0.0, in, out, result);
}

void SimplexCutIntegrationRules::GetVolumeIntegrationRule(
   ElementTransformation &Tr, IntegrationRule &result,
   const IntegrationRule *sir)
{
   MFEM_CONTRACT_VAR(sir);
   Vector dofs;
   Project(Tr, dofs);
   H1_TriangleElement fe(lsOrder);
   IntegrationRule out, surf;
   GetRules(fe, dofs, 0.0, result, out, surf);
}

void SimplexCutIntegrationRules::GetSurfaceWeights(ElementTransformation &Tr,
                                                   const IntegrationRule &sir,
                                                   Vector &weights)
{
   Vector dofs;
   Project(Tr, dofs);
   H1_TriangleElement fe(lsOrder);
   const CutLevelSet ls(fe, dofs, 0.0);
   weights.SetSize(sir.GetNPoints());
   for (int i = 0; i < sir.GetNPoints(); i++)
   {
      const IntegrationPoint &ip = sir.IntPoint(i);
      real_t g[2];
      ls.Grad(ip.x, ip.y, g);
      const real_t gn = std::sqrt(g[0] * g[0] + g[1] * g[1]);
      MFEM_VERIFY(gn > 0, "the level set's gradient vanishes on the interface");
      const real_t tx = -g[1] / gn, ty = g[0] / gn;
      Tr.SetIntPoint(&ip);
      const DenseMatrix &J = Tr.Jacobian();
      const real_t jx = J(0, 0) * tx + J(0, 1) * ty;
      const real_t jy = J(1, 0) * tx + J(1, 1) * ty;
      weights(i) = std::sqrt(jx * jx + jy * jy);
   }
}

}
