import { Maybe } from "../Maybe/index.js";
import { NArray } from "../NArray/index.js";
import { Pair } from "../Pair/index.js";

// TreeNode :: () |
//             { 
//                  key: comparable, 
//                  value: any, 
//                  left: TreeNode, 
//                  right: TreeNode, 
//                  size: number
//             }

// empty tree node () is null


function createNode(key, value, left = null, right = null) {
    const node = {
        type: "TreeNode",
        key: key,
        value: value,
        left: left,
        right: right,
        size: 1
    };
    node.size = computeSize(node);
    return node;
}

function computeSize(treeNode) {
    if (treeNode === null || treeNode.size === 0) {
        return 0;
    }
    return 1 + (treeNode.left?.size ?? 0) + (treeNode.right?.size ?? 0);
}

// Split treeNode T into:
// leftTree  = keys <= x
// rightTree = keys > x
function split(T, x, compareFunc) {
    if (T === null || T.size === 0) {
        return [null, null];
    }
    
    if (compareFunc(x, T.key) <= 0) {
        // if x <= T.key, then T.right keeps constant
        // need to split left subtree
        const [leftTree, middleTree] = split(T.left, x, compareFunc);

        // new Tree will be the right split, hence its T.left should be > x
        return [leftTree, createNode(T.key, T.value, middleTree, T.right)];
    } else {
        // if x > T.key, then T.left keeps constant
        // need to split right subtree
        const [middleTree, rightTree] = split(T.right, x, compareFunc);

        // new Tree will be the left split, hence its T.right should be < x
        return [createNode(T.key, T.value, T.left, middleTree), rightTree];
    }
}

function put(treeNode, key, value, opts) {
    const {compareFunc, random} = opts;
    if (treeNode === null || treeNode.size === 0) {
        return createNode(key, value);
    }

    const n = treeNode.size;
    const coin = Math.floor(random() * (n + 1)) === 0;
    if(coin) {
      // Enters with probability = 1 / (n + 1)
      const [leftT, rightT] = split(treeNode, key, compareFunc);
      const newNode = createNode(key, value);
      newNode.left = leftT;
      newNode.right = rightT;
      newNode.size = computeSize(newNode);
      return newNode;
    }

    // normal binary search tree insertion
    if (compareFunc(key, treeNode.key) < 0) {
        treeNode.left = put(treeNode.left, key, value, opts);
    } else {
        treeNode.right = put(treeNode.right, key, value, opts);
    }
    treeNode.size = computeSize(treeNode);
    return treeNode;
}

function get(treeNode, key, compareFunc) {
    if (treeNode === null || treeNode.size === 0) {
        return Maybe.none();
    }
    if (compareFunc(key, treeNode.key) < 0) {
        return get(treeNode.left, key, compareFunc);
    } else if (compareFunc(key, treeNode.key) > 0) {
        return get(treeNode.right, key, compareFunc);
    } else {
        return Maybe.some(treeNode.value);
    }
}

function update(treeNode, key, value, compareFunc) {
    const comparison = compareFunc(key, treeNode.key);
    if (comparison < 0) {
        treeNode.left = update(treeNode.left, key, value, compareFunc);
    } else if (comparison > 0) {
        treeNode.right = update(treeNode.right, key, value, compareFunc);
    } else {
        treeNode.value = value;
    }
    return treeNode;
}

export class Tree {
    constructor(compareFunc = (a, b) => a - b, random = Math.random) {
        this.root = null;
        this._size = 0;
        // compareFunc < 0 means a < b
        // compareFunc > 0 means a > b
        // compareFunc === 0 means a == b
        this.compareFunc = compareFunc;
        this.random = random; // for unit tests
    }

    // ========== Core State Operations ==========

    isEmpty() {
        return this.root === null;
    }

    size() {
        return this._size;
    }

    // ========== Read Operations ==========

    get(key) {
      return get(this.root, key, this.compareFunc);
    }

    has(key) {
        return get(this.root, key, this.compareFunc).isSome();
    }

    getEntries() {
        const entries = new NArray();
        function traverse(node) {
            if (node === null || node.size === 0) {
                return;
            }
            traverse(node.left);
            entries.push(Pair.of(node.key, node.value));
            traverse(node.right);
        }
        traverse(this.root);
        return entries;
    }

    // ========== Write Operations ==========

    put(key, value) {
        if (this.has(key)) {
            this.root = update(this.root, key, value, this.compareFunc);
        } else {
            this.root = put(this.root, key, value, {
                compareFunc: this.compareFunc,
                random: this.random
            });
        }
        this._size = this.root ? this.root.size : 0;
        return this;

    }

    del() {
        // TODO in future
    }
}