# Proposal: curved boundaries and adaptive FEA meshes

Status: proposed; not implemented.

## Objective

Support curved edges and more complex analysis domains, then introduce local mesh
refinement without losing the scalable GPU/CPU backend, reliable boundary-condition
mapping or independent verification of the optimized solid.

## Current limitations

The plugin represents a boundary edge as a straight segment. `edge_segment` in
`src/lib.rs` compares the endpoint distance with the reported edge length and
rejects curves. Distributed edge conditions in `src/conditions.rs` have a similar
restriction. Removing these checks alone would replace curves with straight chords
and produce incorrect analysis domains or load regions.

Point picks can currently place loads or fixtures on curved edges. They do not
resolve curved outlines in the 2D domain mesher. Distributed face conditions
currently require planar faces.

The compute backend uses structured quad4/hex8 elements on uniform grids. Local
refinement requires new connectivity, coarse-grid transfer, constraint handling
and GPU kernels. Increasing the global resolution is not adaptive meshing.

## Stage 1: curved boundaries and complex domains

1. Audit the installed SolidCraft API for exact curve evaluation, edge sampling,
   trimmed-face boundaries and persistent references. Establish what is available
   in released applications without building SolidCraft from source.
2. Preserve exact CAD references for identifying selected bodies, faces and edges.
   Derive tolerance-controlled analysis approximations from those references;
   never use a display mesh to decide which CAD entity a selection means.
3. Support curved planar outlines, closed circular edges, holes, multiple boundary
   loops and mixed straight/curved edges. Use a physical chord-error tolerance,
   bounded sampling and explicit errors for unsupported or invalid geometry.
4. Map distributed edge forces and fixtures onto the sampled analysis boundaries.
   Distinguish total resultant force from load intensity and use appropriate
   geometric weights so refinement preserves the requested resultant. Preserve
   multiple selections, vector directions and fixture types.
5. Show the analysis boundary and mapped conditions before solving. Report the
   approximation tolerance and mapped node counts so users can inspect placement.

Keep the existing uniform solver for this stage to isolate geometry and mapping
changes from changes to the numerical solver. General curved solid bodies belong
to the 3D solid workflow; non-planar shells require a separate element formulation
and are outside this proposal's first implementation.

## Stage 2: adaptive analysis mesh

1. Introduce a mesh interface separating geometry, connectivity, material/design
   variables, boundary conditions and result fields from uniform-grid indexing.
   Retain the uniform path as a reference and efficient option.
2. Evaluate balanced quadtree refinement in 2D, then octree refinement in 3D.
   Resolve hanging-node constraints consistently. Compare this approach with
   conforming unstructured meshes before selecting the production representation.
3. Refine around geometric curvature, thin features, loads and fixtures, and use
   an estimated solution-error indicator for further refinement. Avoid refining
   indefinitely at point-load or sharp-corner stress singularities.
4. Preserve symmetry and positive definiteness of constrained operators. Extend
   multigrid transfer and coarse operators to the chosen mesh representation;
   do not assume the existing uniform-grid transfers remain valid.
5. Implement matching CPU and GPU operators using compact connectivity and
   device-resident iteration data. Keep explicit memory budgets and CPU fallback
   with a reported reason when a device cannot support a job.
6. Visualize refinement levels and element sizes. Keep display simplification
   independent of analysis resolution and retain full-resolution result fields.

Start with 2D adaptation and verify its numerical behavior before extending to 3D.

## Stage 3: adaptive topology optimization

1. Separate design resolution from analysis resolution where useful. Define how
   density, sensitivities and displacement transfer between mesh levels.
2. Specify the sensitivity/density filter radius in physical units. Preserve the
   intended length scale when local element sizes change.
3. Preserve material volume using element measures and conservative density
   transfer. Keep load/fixture protection effective across refinement changes.
4. Adapt at controlled intervals rather than rebuilding the mesh every iteration.
   Reuse solver data where valid and warm-start through consistent field transfer.
5. Re-evaluate objective and error estimates after adaptation. Prevent coarsening
   from hiding thin members or important boundary features.
6. After material removal, independently solve the retained solid and check
   connectivity, restraints, true residuals, reactions and estimated analysis error.
   Report density-model metrics separately from retained-solid metrics.

## Validation and acceptance criteria

- Curved-boundary tests cover circular and annular plates, mixed line/arc outlines,
  holes and representative spline boundaries. Check geometric approximation error
  as tolerance is tightened.
- Mapping tests cover curved distributed supports and loads, multiple selections,
  inclined forces and total-resultant preservation under mesh refinement.
- Compare adaptive and uniform solutions using analytic cases where available,
  the assembled FieldCraft solver on suitable small models, and independently
  refined reference solutions. Check displacement, compliance and reaction balance.
- Verify transfer consistency, hanging-node constraints, operator symmetry and
  positive definiteness, and true-residual convergence on both CPU and GPU.
- Test refinement/coarsening conservation and physical filter-radius behavior.
  Do not accept a speed improvement obtained by silently reducing accuracy.
- Benchmark complete optimization jobs as well as individual FEA solves. Record
  hardware, device/backend, degrees of freedom, memory, error/residual targets,
  iteration counts and final verification time.
- Every test process has a strict maximum timeout of 60 seconds. Preserve the
  last stage, iteration, residual and elapsed time on timeout. Larger validation
  campaigns must use bounded cases or explicit checkpoint/resume support.
- Exercise malformed geometry, invalid tolerances, excessive refinement, memory
  limits, cancellation and stale-result rejection without crashes or partial imports.

## Delivery order

1. Curved planar domain boundaries and distributed curved-edge conditions on the
   existing uniform backend.
2. Verified 2D adaptive FEA with refinement visualization.
3. 2D adaptive topology optimization and retained-solid verification.
4. Verified 3D adaptive FEA, then 3D adaptive topology optimization.

Keep the current uniform GPU/CPU solver available throughout. Each stage should
have reviewable results and measured accuracy/performance before the next stage
becomes the default workflow.
