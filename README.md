# nabla.js

A Mathematics and Computer Science educational library.

The purpose is to make a bug-free, concise, no dependencies, clear implementation of mathematical/computer science concepts.

The focus is on clarity, correctness, and educational value rather than performance. Although performance is considered, it is secondary to the educational goals.

[![Some of the nabla.js demos](assets/promo.webp)](assets/promo.mp4)

[Watch the video in full quality](assets/promo.mp4) (61 s, no sound).

# nabla.js src/
- [x] Pairs (products)
- [x] Either (co-products)
- [x] Tuples (n-ary products)
- [x] Maybe (option type)
- [x] Try (exception handling)
- [x] Lists (linked lists)
- [x] Sets (unordered collections of unique elements)
- [x] Stack
- [x] Queue
- [x] Priority queue
- [x] Streams (lazy lists)
- [x] Arrays (dynamic contiguous arrays)
- [x] NDimensional arrays
- [x] Hash maps
- [x] Parser combinator builder (recursive descent parsers)
- [x] Symbolic mathematics
    - [x] Symbolic differentiation
    - [x] Algebraic simplification
- [x] Randomized Tree Map
- [x] Graphs (Laplacian, gradient, shortest paths, k-nearest neighbors)
- [x] Triangle meshes and discrete exterior calculus
- [x] Real numbers
- [x] Complex numbers
- [x] Dual numbers
- [x] Vectors
- [x] Matrices (dense and sparse)
- [x] Numerical Linear algebra
    - [x] Eigenvalue decomposition
    - [x] Solve linear systems (iterative)
- [x] Optimization algorithms
    - [x] Stochastic gradient descent
    - [x] AdamW
    - [x] Nesterov accelerated gradient descent
- [x] Automatic differentiation (reverse mode)
- [x] Machine learning algorithms
    - [x] Kernel ridge regression
    - [x] K-means clustering
    - [x] Hierarchical K-means (nearest neighbor search)
    - [x] Principal component analysis
    - [x] Deep neural networks
    - [x] Transformers (character level GPT)
    - [x] Manifold learning algorithms (metric multidimensional scaling, spectral parameterization)
- [x] Optimal transport (Sinkhorn)
- [x] Geodesic distance and polar coordinates (heat method)
- [x] Position based dynamics
- [x] Edit distance


# Demos

- Functional programming
    - Pair, Either and Tuples
    - Maybe and Try monads
    - Streams (lazy lists)
- Data structures
    - List, Array and Set
    - Stack, Queue and Priority queue
    - HashMap and randomized Tree
- Numbers and linear algebra
    - Real, complex and dual numbers
    - NDArray image operations and linear algebra
- Symbolic computation and parsing
    - Symbolic expressions
    - Parser: symbolic calculator
    - Edit distance
- Regression and classification
    - Regression with neural networks and symbolic models
    - Two spirals classification with neural networks
    - Two spirals classification with kernel ridge regression
- Neural graphics
    - MNIST and celebrity faces image generation and interpolation (neural networks and kernel ridge regression)
    - MNIST nearest neighbor in the space of neural network weights
    - Point cloud SDFs with neural networks and kernels
- Dimensionality reduction
    - MNIST and celebrity faces exploration
    - MNIST compression (PCA and autoencoder)
    - MNIST and celebrity faces 3D data projection (PCA, metric MDS, autoencoder)
    - MNIST and celebrity faces 2D embedding decoder
    - Manifold learning on meshes and swiss roll
- Clustering and nearest neighbor search
    - MNIST K-means and Wasserstein K-means
    - Spectral clustering of point clouds
    - Hierarchical K-means: mesh clustering and unsigned distance field
    - MNIST nearest neighbor
- Spectral point clouds
    - k-nearest-neighbor graph
    - Normals
    - Laplacian eigen functions
    - Point cloud compression
    - Heat equation
    - Wave equation
    - Poisson equation
    - Geodesic distance with the heat method
    - Cut locus
    - Geodesic polar parameterization: distance and angle around a source
    - Uniformization
- Discrete exterior calculus on meshes
    - Spectral parameterization: color vertices with a checker pattern in spectral coordinates
    - Subdivision: split each triangle into four and project onto a sphere
    - Uniformization with conformalized mean curvature flow
    - Circular coordinates from harmonic 1-forms
- Generative models
    - Flow matching: spiral, meshes and MNIST
    - Unsigned distance field gradient flow: spiral, meshes and MNIST
    - MicroGPT: character level GPT (after Karpathy's microGPT) trained on the New Testament, next character prediction
- Optimal transport
    - Spiral and mesh point cloud interpolation
    - MNIST interpolation (pixels, densities and drawings)
- Soft body simulation (position based dynamics)
    - Point cloud
    - Ragdoll
