import { NMath } from "../NMath/index.js";

const { vec, mat } = NMath;

//========================================================================================
/*                                                                                      *
 *                            POSITIONAL BASED DYNAMICS (PBD)                           *
 *                                                                                      */
//========================================================================================


const PBD = {};

PBD.new = function (graph, options = {}) {
    if (!graph) throw new Error("Graph is required");
    if (!graph.vertices) throw new Error("Graph must have vertices");
    if (!graph.edges) throw new Error("Graph must have edges");

    const {
        iterations = 10,
        externalForcesFn = () => vec(0, 0, -1),
        collisionFn = () => vec(0, 0, 0)
    } = options;

    const verticesPositions = {};
    const verticesVelocities = {};
    const edgeLengths = {};
    const prevPositions = {}; // For Verlet integration

    const ans = {
        verticesPositions,
        verticesVelocities,
        edgeLengths,
        
        update: function (time, dt) {
            if (dt === 0 || dt > 0.1) return; // Skip if paused or large jump

            const vertices = graph.getVertices();
            const edges = graph.getEdges();

            // Step 1: Apply external forces and update velocities
            vertices.forEach(({id}) => {
                if (!verticesPositions[id]) return;

                const force = externalForcesFn(id);
                if (verticesVelocities[id]) {
                    verticesVelocities[id] = verticesVelocities[id].add(force.scale(dt));
                } else {
                    verticesVelocities[id] = force.scale(dt);
                }
            });

            // Step 2: Verlet integration - predict new positions
            vertices.forEach(({id}) => {
                if (!verticesPositions[id]) return;

                const pos = verticesPositions[id];
                const prevPos = prevPositions[id] || pos;
                const vel = verticesVelocities[id] || vec.zero(3);

                // pos_new = pos + (pos - pos_old) + accel * dt²
                // accel is already applied to velocity, so: pos_new = pos + vel*dt + accel*dt² ~ 2*pos - pos_old + vel*dt
                const newPos = pos.scale(2).sub(prevPos).add(vel.scale(dt));

                prevPositions[id] = pos;
                verticesPositions[id] = newPos;
            });

            // Step 3: Solve constraints (edge length preservation) - iterative
            for (let iter = 0; iter < iterations; iter++) {
                edges.forEach(({id}) => {
                    const [i, j] = id.split('_');
                    
                    if (!verticesPositions[i] || !verticesPositions[j]) return;
                    if (!edgeLengths[id]) return;

                    const pos_i = verticesPositions[i];
                    const pos_j = verticesPositions[j];
                    const targetLength = edgeLengths[id];

                    const delta = pos_j.sub(pos_i);
                    const currentLength = delta.length();

                    if (currentLength < 0.0001) return; // Avoid division by zero

                    const correction = (currentLength - targetLength) / currentLength;
                    const correction_vec = delta.scale(correction * 0.5);

                    verticesPositions[i] = pos_i.add(correction_vec);
                    verticesPositions[j] = pos_j.sub(correction_vec);
                });
            }

            // Step 4: Resolve collisions
            vertices.forEach(({id}) => {
                if (!verticesPositions[id]) return;

                const correction = collisionFn(id, verticesPositions[id]);
                verticesPositions[id] = verticesPositions[id].add(correction);

                // Reset velocity component in collision direction
                if (correction.length() > 0.0001) {
                    const vel = verticesVelocities[id] || vec.zero(3);
                    // Simple: zero out velocity in direction of correction
                    verticesVelocities[id] = vec.zero(3);
                }
            });

            // Step 5: Update velocities based on position change
            vertices.forEach(({id}) => {
                if (!verticesPositions[id] || !prevPositions[id]) return;

                const pos = verticesPositions[id];
                const prevPos = prevPositions[id];
                const newVel = pos.sub(prevPos).scale(1 / dt);
                verticesVelocities[id] = newVel;
            });
        }
    };
    return ans;
};

export { PBD };
