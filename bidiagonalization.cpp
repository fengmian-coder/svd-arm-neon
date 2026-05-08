// bidiagonalization.cpp
// 将 m×n 矩阵（本框架保证m ≥ n）通过 Householder 变换化为上双对角形
//
// 算法说明（你需要结合代码看）：
// 对上双对角化，需要交替从左侧和右侧应用 Householder 变换：
// 第 k 步（k = 0, 1, ..., n-1）：
//    - 从左侧作用 H_k，消去第 k 列中位置 (k+1,k), (k+2,k), ..., (m-1,k) 的元素
//    - 如果 k < n-2，从右侧作用 V_k，消去第 k 行中位置 (k,k+2), (k,k+3), ..., (k,n-1) 的元素
//
// 例如，对一个 4x4 矩阵 A，第一步 k=0：
//   - 从左侧作用 H_0，消去 A(1,0), A(2,0), A(3,0)，得到 B_0，同时更新 U = U * H_0
//   - 从右侧作用 V_0，消去 B_0(0,2)，B_0(0,3)，得到 B_1，同时更新 V = V * V_0
//
// 最终得到上双对角矩阵 B，只有主对角线和上次对角线有非零元素
//
// 本组件输出：A = U * B * V^T
// 其中 U（m×m）和 V（n×n）均为正交矩阵，B（m×n）为上双对角矩阵

#include "matrix.h"
#include <cmath>
#include <stdexcept>
#include <vector>
#include <arm_neon.h>

// 辅助函数，计算向量的范数（平方和开根）
static double vector_norm(const std::vector<double> &v)
{
    double sum = 0.0;
    for (double x : v)
        sum += x * x;
    return std::sqrt(sum);
}

static double dot_self_simd(const std::vector<double> &v)
{
    const int len = static_cast<int>(v.size());
    float64x2_t acc = vdupq_n_f64(0.0);

    int i = 0;
    for (; i + 1 < len; i += 2)
    {
        float64x2_t x = vld1q_f64(v.data() + i);
        acc = vaddq_f64(acc, vmulq_f64(x, x));
    }

    double tmp[2];
    vst1q_f64(tmp, acc);

    double sum = tmp[0] + tmp[1];
    for (; i < len; ++i)
    {
        sum += v[i] * v[i];
    }

    return sum;
}

// 从左侧作用 Householder:
// B[k:m, k:n] -= beta * v * (v^T * B[k:m, k:n])
// U[:, k:m]   -= beta * (U[:, k:m] * v) * v^T
static void apply_left_householder_simd(Matrix &B, Matrix &U,
                                        const std::vector<double> &v,
                                        int k, double beta)
{
    const int m = B.rows();
    const int n = B.cols();

    const int brow_count = m - k;
    const int bcol_count = n - k;

    std::vector<double> w(bcol_count, 0.0);

    // 原代码是 j 外层、i 内层，会按列访问 B，cache locality 差。
    // 这里改为 i 外层、j 内层，让 B 的访问沿行连续，并在 j 方向使用 NEON。
    for (int i = 0; i < brow_count; ++i)
    {
        const double vi = v[i];
        const float64x2_t vvi = vdupq_n_f64(vi);
        double *brow = &B.at(k + i, k);

        int j = 0;
        for (; j + 1 < bcol_count; j += 2)
        {
            float64x2_t vw = vld1q_f64(w.data() + j);
            float64x2_t vb = vld1q_f64(brow + j);
            vw = vaddq_f64(vw, vmulq_f64(vvi, vb));
            vst1q_f64(w.data() + j, vw);
        }

        for (; j < bcol_count; ++j)
        {
            w[j] += vi * brow[j];
        }
    }

    // B -= beta * v * w
    for (int i = 0; i < brow_count; ++i)
    {
        const double scale = beta * v[i];
        const float64x2_t vscale = vdupq_n_f64(scale);
        double *brow = &B.at(k + i, k);

        int j = 0;
        for (; j + 1 < bcol_count; j += 2)
        {
            float64x2_t vb = vld1q_f64(brow + j);
            float64x2_t vw = vld1q_f64(w.data() + j);
            vb = vsubq_f64(vb, vmulq_f64(vscale, vw));
            vst1q_f64(brow + j, vb);
        }

        for (; j < bcol_count; ++j)
        {
            brow[j] -= scale * w[j];
        }
    }

    // wU = U[:, k:m] * v
    std::vector<double> wU(m, 0.0);
    const int ucol_count = m - k;

    for (int i = 0; i < m; ++i)
    {
        double *urow = &U.at(i, k);
        float64x2_t acc = vdupq_n_f64(0.0);

        int j = 0;
        for (; j + 1 < ucol_count; j += 2)
        {
            float64x2_t vu = vld1q_f64(urow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            acc = vaddq_f64(acc, vmulq_f64(vu, vv));
        }

        double tmp[2];
        vst1q_f64(tmp, acc);

        double sum = tmp[0] + tmp[1];
        for (; j < ucol_count; ++j)
        {
            sum += urow[j] * v[j];
        }

        wU[i] = sum;
    }

    // U[:, k:m] -= beta * wU * v^T
    for (int i = 0; i < m; ++i)
    {
        const double scale = beta * wU[i];
        const float64x2_t vscale = vdupq_n_f64(scale);
        double *urow = &U.at(i, k);

        int j = 0;
        for (; j + 1 < ucol_count; j += 2)
        {
            float64x2_t vu = vld1q_f64(urow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            vu = vsubq_f64(vu, vmulq_f64(vscale, vv));
            vst1q_f64(urow + j, vu);
        }

        for (; j < ucol_count; ++j)
        {
            urow[j] -= scale * v[j];
        }
    }
}

// 从右侧作用 Householder:
// B[k:m, k+1:n] -= beta * (B[k:m, k+1:n] * v) * v^T
// V[:, k+1:n]   -= beta * (V[:, k+1:n] * v) * v^T
static void apply_right_householder_simd(Matrix &B, Matrix &V,
                                         const std::vector<double> &v,
                                         int k, double beta)
{
    const int m = B.rows();
    const int n = B.cols();

    const int row_count = m - k;
    const int col_count = n - k - 1;
    const int base_col = k + 1;

    std::vector<double> w(row_count, 0.0);

    // w = B[k:m, k+1:n] * v
    for (int i = 0; i < row_count; ++i)
    {
        double *brow = &B.at(k + i, base_col);
        float64x2_t acc = vdupq_n_f64(0.0);

        int j = 0;
        for (; j + 1 < col_count; j += 2)
        {
            float64x2_t vb = vld1q_f64(brow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            acc = vaddq_f64(acc, vmulq_f64(vb, vv));
        }

        double tmp[2];
        vst1q_f64(tmp, acc);

        double sum = tmp[0] + tmp[1];
        for (; j < col_count; ++j)
        {
            sum += brow[j] * v[j];
        }

        w[i] = sum;
    }

    // B -= beta * w * v^T
    for (int i = 0; i < row_count; ++i)
    {
        const double scale = beta * w[i];
        const float64x2_t vscale = vdupq_n_f64(scale);
        double *brow = &B.at(k + i, base_col);

        int j = 0;
        for (; j + 1 < col_count; j += 2)
        {
            float64x2_t vb = vld1q_f64(brow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            vb = vsubq_f64(vb, vmulq_f64(vscale, vv));
            vst1q_f64(brow + j, vb);
        }

        for (; j < col_count; ++j)
        {
            brow[j] -= scale * v[j];
        }
    }

    // wV = V[:, k+1:n] * v
    std::vector<double> wV(n, 0.0);

    for (int i = 0; i < n; ++i)
    {
        double *vrow = &V.at(i, base_col);
        float64x2_t acc = vdupq_n_f64(0.0);

        int j = 0;
        for (; j + 1 < col_count; j += 2)
        {
            float64x2_t vvmat = vld1q_f64(vrow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            acc = vaddq_f64(acc, vmulq_f64(vvmat, vv));
        }

        double tmp[2];
        vst1q_f64(tmp, acc);

        double sum = tmp[0] + tmp[1];
        for (; j < col_count; ++j)
        {
            sum += vrow[j] * v[j];
        }

        wV[i] = sum;
    }

    // V[:, k+1:n] -= beta * wV * v^T
    for (int i = 0; i < n; ++i)
    {
        const double scale = beta * wV[i];
        const float64x2_t vscale = vdupq_n_f64(scale);
        double *vrow = &V.at(i, base_col);

        int j = 0;
        for (; j + 1 < col_count; j += 2)
        {
            float64x2_t vvmat = vld1q_f64(vrow + j);
            float64x2_t vv = vld1q_f64(v.data() + j);
            vvmat = vsubq_f64(vvmat, vmulq_f64(vscale, vv));
            vst1q_f64(vrow + j, vvmat);
        }

        for (; j < col_count; ++j)
        {
            vrow[j] -= scale * v[j];
        }
    }
}
// 将 m×n 矩阵 A（m ≥ n）化为上双对角形，返回 B，同时输出 U（m×m）和 V（n×n）
Matrix to_bidiagonal(const Matrix &A, Matrix &U, Matrix &V)
{
    if (A.rows() < A.cols())
    {
        throw std::invalid_argument("to_bidiagonal: requires m >= n");
    }

    const int m = A.rows();
    const int n = A.cols();
    Matrix B = A;

    // U = I_m，V = I_n
    U = Matrix(m, m, 0.0);
    for (int i = 0; i < m; ++i)
        U.at(i, i) = 1.0;
    V = Matrix(n, n, 0.0);
    for (int i = 0; i < n; ++i)
        V.at(i, i) = 1.0;

    for (int k = 0; k < n; ++k)
    {
        // ================================================================
        // 步骤 1: 从左侧作用 Householder 变换，消去第 k 列中对角线以下的元素
        // ================================================================

        // 提取第 k 列从第 k 行往下的子向量
        // 例如：k=0 时提取 A(0:m-1, 0)，长度为 m-k+1 ; k=1 时提取 A(1:m-1, 1)
        std::vector<double> x(m - k);
        for (int i = 0; i < m - k; ++i)
        {
            x[i] = B.at(k + i, k);
        }

        double norm_x = vector_norm(x);

        if (norm_x > 1e-14 && k < m - 1)
        {
            // sign(x[0])：此处规定 x[0]==0 时取 +1
            double sigma = (x[0] >= 0.0 ? 1.0 : -1.0) * norm_x;

            // 实际上这里是+或者-都可以，手册里 Householder 一节是 -αe_1
            // 但我们这里 sigma 取了 sign(x[0]) * norm_x，所以是 +sigma * e_1 的形式
            std::vector<double> v(x);
            v[0] += sigma; // v = x + sigma * e_1

            // 计算 v^T v
            // 计算 v^T v
double vTv = dot_self_simd(v);

// TODO(SIMD编程)：此处的Householder变换可以通过 SIMD 指令加速
if (vTv > 1e-28)
{
    const double beta = 2.0 / vTv;
    apply_left_householder_simd(B, U, v, k, beta);
}
        }

        // 清除第 k 列中对角线以下的元素
        // 理论上应为 0，但不能完全保证全是 0，这里强制置零
        for (int i = k + 1; i < m; ++i)
        {
            B.at(i, k) = 0.0;
        }

        // ================================================================
        // 步骤 2: 从右侧作用 Householder 变换，消去第 k 行中 (k,k+2) 及右边的元素
        //        （只在 k < n-2 时需要）
        // ================================================================

        if (k < n - 2)
        {
            // 提取第 k 行从第 k+1 列往右的子向量（长度 n-k-1）
            std::vector<double> y(n - k - 1);
            for (int j = 0; j < n - k - 1; ++j)
            {
                y[j] = B.at(k, k + 1 + j);
            }

            // 与之前类似，计算模长
            double norm_y = vector_norm(y);

            if (norm_y > 1e-14)
            {
                double sigma = (y[0] >= 0.0 ? 1.0 : -1.0) * norm_y;

                // 构造 Householder 向量 v = y + sigma * e_1
                std::vector<double> v(y);
                v[0] += sigma;

               double vTv = 0.0;
for (double vi : v)
    vTv += vi * vi;

// TODO(SIMD编程)：此处的Householder变换可以通过 SIMD 指令加速，你可以尝试实现
if (vTv > 1e-28)
{
    const double beta = 2.0 / vTv;

    // 注意：这里是从右侧作用 V_k
    // B_new = B_old * V_k = B_old - beta * (B_old * v) * v^T
    std::vector<double> w(m - k, 0.0);
    for (int i = 0; i < m - k; ++i)
        for (int j = 0; j < n - k - 1; ++j)
            w[i] += B.at(k + i, k + 1 + j) * v[j];
    for (int i = 0; i < m - k; ++i)
        for (int j = 0; j < n - k - 1; ++j)
            B.at(k + i, k + 1 + j) -= beta * w[i] * v[j];

    // 累积 V：V_new = V_old * V_k
    // V[:, k+1:n] -= beta * (V[:, k+1:n] * v) * v^T
    std::vector<double> wV(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n - k - 1; ++j)
            wV[i] += V.at(i, k + 1 + j) * v[j];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n - k - 1; ++j)
            V.at(i, k + 1 + j) -= beta * wV[i] * v[j];
}
            }

            // 强制置零
            for (int j = k + 2; j < n; ++j)
            {
                B.at(k, j) = 0.0;
            }
        }
    }

    return B;
}
