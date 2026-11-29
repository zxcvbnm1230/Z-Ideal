# z-ideal-physics

Engine-facing physics contracts and the isolated Box3D adapter. Backend types
are not part of the engine-facing public API.

## Fixed-step timing

FixedStepAccumulator converts variable frame durations into a bounded number
of fixed simulation steps. The default policy uses a 16,666,667 ns step and a
maximum of eight catch-up steps per frame. When that limit is reached, excess
whole steps are dropped and the fractional remainder is retained. The returned
interpolation alpha is for presentation only; interpolated transforms must not
be written back into simulation state.

Pausing clears pending accumulated time, and frame durations supplied while
paused are ignored and reported as dropped_time. Resuming starts with an empty
accumulator. `validate_advance` checks elapsed-time overflow without mutating
state, allowing runtime coordinators to reject invalid frame deltas before
running lifecycle callbacks or synchronizing other subsystems. Callers execute
each returned simulation step sequentially.

## Box3D world adapter

PhysicsWorld owns one Box3D world and exposes engine math types, validated
body/collider descriptors, and world-unique generation-checked body handles.
The Box3D Foundation is process-wide: the first PhysicsWorld freezes
length_units_per_meter for the process, and later worlds must request the same
scale. A conflicting scale is reported by the backend and is never silently
converted.

The initial adapter supports static, kinematic and dynamic rigid bodies with
sphere or box colliders. Collider filters use category and mask bitsets;
collisions require the Box3D filter rules to accept the pair. Body creation is
transactional: if shape creation fails after native body creation, the adapter
destroys the partially created body. If rollback also fails, both errors are
returned. Destroying a body invalidates its handle; reusing a slot increments
its generation. Handles from another PhysicsWorld are rejected.

PhysicsWorld::step advances exactly one configured fixed step and uses the
configured Box3D solver substep count. The separate FixedStepAccumulator
decides how many such calls the runtime should make for a rendered frame.
Bodies can also have their world transform and linear velocity updated through
validated engine-facing methods.

## Queries and events

PhysicsWorld::cast_ray accepts a world-space origin and a displacement to the
ray endpoint. Query category/mask bits filter candidate shapes. Results contain
engine body handles, world-space hit point and normal, and a normalized hit
fraction. Box3D traversal order is unspecified; the adapter sorts results by
fraction, then by body slot and generation for ties.

ColliderDesc enables contact and sensor begin/end event generation. After each
successful PhysicsWorld::step, events() exposes an owned snapshot for that
step. Contact pairs are canonicalized by body handle; event kinds are ordered
ContactBegin, ContactEnd, SensorBegin, SensorEnd, then by body-handle pair.
Sensor events preserve sensor/visitor roles. Destroyed-body shape identities
are retained through the next step so end events can still map to the original
generation-safe body handle. A subsequent step replaces the event snapshot.

PhysicsScene translates event handles and ray hits to scene Entity handles.
Read scene events after stepping and before the next step replaces the
snapshot. If a body was destroyed during synchronization, its entity handle
is still available in the resulting end-event snapshot, even if the entity
itself has been despawned. Scene ray queries resolve only currently live
physics bindings.

## ECS scene synchronization

The scene crate provides serializable, validated RigidBody and Collider
components. PhysicsScene owns a PhysicsWorld and maps live scene Entity
handles to generation-safe physics handles.

Call synchronize before stepping to create bodies for entities carrying both
components, update static/kinematic poses, recreate bodies when descriptors
change, and destroy bodies after component removal or entity despawn. It first
validates all participating world transforms and complete scaled body/collider
descriptors before changing native bodies. This protects existing bodies from
invalid component values introduced through mutable ECS access. Native backend
allocation failures during the subsequent create/destroy operations can still
leave a partially synchronized set; callers should retry synchronization after
resolving the reported error. After one or more fixed steps, call
writeback_dynamic_transforms to copy dynamic poses into scene Transform
components. It does not perform presentation interpolation.

PhysicsScene composes the complete ECS parent chain and submits world-space
body poses. Dynamic world poses are converted back into local transforms after
simulation. Parent and child dynamic bodies are written back in hierarchy order
so a child's local pose is solved against its parent's newly simulated pose.

Collider scale is baked into primitive dimensions. Box colliders support
non-uniform positive world scale; sphere colliders require uniform positive
world scale. Singular, reflected or sheared world matrices are rejected rather
than approximated. If a dynamic collider's scale changes, its native shape is
recreated while preserving the current simulated pose and velocity. Scene
entities with only one of RigidBody or Collider do not participate.

## Current scope boundaries

Ray casts, convex shape casts, overlap queries, parented physics transforms,
primitive collider scaling and weld joints are implemented. Weld joints use
world-unique generation-checked handles, body-local constraint frames and
validated non-negative tuning parameters. Destroying either connected body
invalidates the joint handle; explicit joint destruction optionally wakes the
connected bodies. Joint handles and Box3D-specific IDs/types remain private to
the adapter boundary except for engine-owned opaque handle types.

The pinned backend is boxddd 0.4.0, an experimental 0.x safe wrapper around
Box3D. It builds the vendored native C engine for supported desktop targets.
The workspace Rust MSRV is 1.92 to satisfy the backend's documented MSRV.

## Queries

The world adapter supports ray casts, convex shape casts and convex overlap
queries. Shape queries accept sphere, box and Y-aligned capsule proxies with
world-space origins, orientations and displacements. Query category/mask bits
use Box3D filtering. Cast results are sorted by hit fraction and stable body
handle; overlap results are sorted by stable body handle. PhysicsScene provides
matching methods that translate results to ECS Entity handles. Query dimensions
are expressed directly in engine world units; scene collider scaling does not
change caller-supplied query dimensions.


Ray queries use a world-space displacement rather than a normalized direction.
The origin and displacement must be finite, the displacement must be non-zero,
and its squared length must remain finite. Invalid ray inputs return
`PhysicsError::InvalidRayCast`; shape-query input errors return
`PhysicsError::InvalidQuery`.
