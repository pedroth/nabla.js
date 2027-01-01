import { NMath } from "../NMath/index.js";

const { vec, mat } = NMath;

//========================================================================================
/*                                                                                      *
 *                                          PCA                                         *
 *                                                                                      */
//========================================================================================

const PCA = {}
// data: array<array[size: D]<number>>, numComponents: number of principal components to keep
PCA.new = function (data, numComponents, options = {}) {
    //const { } = options;
    // Center the data
    const n = data.length;
    const d = data[0].length;
    let mean = vec.zero(d);
    let originalData = [...data];
    for (let i = 0; i < n; i++) {
        originalData[i] = vec(...data[i]);
        mean = mean.add(originalData[i]);
    }
    mean = mean.scale(1 / n);
    let centeredData = []
    for (let i = 0; i < n; i++) {
        centeredData.push(originalData[i].sub(mean));
    }

    const { eigenvalues, eigenvectors } = n < d
        ? gramEigen(centeredData, numComponents)
        : covarianceEigen(centeredData, numComponents);
    return {
        mean,
        principalValues: eigenvalues,
        components: eigenvectors,
        gen: (coordinates) => {
            let n = Math.min(coordinates.length, eigenvectors.length);
            let sample = mean;
            for (let i = 0; i < n; i++) {
                sample = sample.add(eigenvectors[i].scale(coordinates[i] * Math.sqrt(Math.max(0, eigenvalues[i]))));
            }
            return sample;
        },
        proj: (sample) => {
            let sampleVec = vec(...sample);
            let n = numComponents;
            let coordinates = new Array(n);
            for (let i = 0; i < n; i++) {
                coordinates[i] = sampleVec.sub(mean).dot(eigenvectors[i]) / Math.sqrt(Math.max(0, eigenvalues[i]));
            }
            return coordinates;
        }
    };
}

// Eigenvectors of the d x d covariance matrix C = X X^T / (n - 1), where X (d x n) has the centered samples as columns.
function covarianceEigen(centeredData, numComponents) {
    const n = centeredData.length;
    const d = centeredData[0].dim;
    let covarianceMatrix = mat.zero(d, d);
    for (let i = 0; i < n; i++) {
        covarianceMatrix = covarianceMatrix.add(centeredData[i].outer(centeredData[i]));
    }
    covarianceMatrix = covarianceMatrix.scale(1 / (n - 1)); // to get variance
    return covarianceMatrix.eigen({ k: numComponents });
}

// With fewer samples than dimensions (n < d), compute the eigenpairs from the n x n Gram matrix
// G = (X^T X) / (n - 1). For C = (X X^T) / (n - 1), G u = lambda u implies:
//   C (X u) = (1 / (n - 1)) X (X^T X u) = X G u = lambda (X u),
// so X u, when it is not zero, is an eigenvector of C with eigenvalue lambda (normalize before use).
// The power method then multiplies n x n matrices instead of d x d ones, for each of the numComponents eigenpairs.
function gramEigen(centeredData, numComponents) {
    const n = centeredData.length;
    const gramData = new Array(n * n);
    for (let i = 0; i < n; i++) {
        for (let j = i; j < n; j++) {
            const value = centeredData[i].dot(centeredData[j]) / (n - 1);
            gramData[i * n + j] = value;
            gramData[j * n + i] = value;
        }
    }
    const { eigenvalues, eigenvectors } = mat(gramData, [n, n]).eigen({ k: numComponents });
    const X = mat.ofVectors(centeredData); // d x n
    return {
        eigenvalues,
        eigenvectors: eigenvectors.map(u => {
            const v = X.prodVec(u);
            const length = v.length();
            // X u is zero for the eigenvalue 0 of G (the centered samples span at most n - 1 dimensions)
            return length > 0 ? v.scale(1 / length) : v;
        }),
    };
}

export { PCA };