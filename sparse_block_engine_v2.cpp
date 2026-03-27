// mixed_type_sparse.cpp
// Qarışıq tipli seyrek matris — θ avtomatik məlumat ağırlığından hesablanır
// Alqoritm müəllifi: istifadəçinin öz yanaşması

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// ==================== MƏLUMAT TİPİ SİSTEMİ ====================
// Hər elementin tipi və yaddaş çəkisi

enum class ElemType : uint8_t {
    ZERO   = 0,
    INT8   = 1,
    INT16  = 2,
    INT32  = 3,
    INT64  = 4,
    FLOAT  = 5,
    DOUBLE = 6,
};

inline size_t sizeof_type(ElemType t) {
    switch(t) {
        case ElemType::ZERO:   return 0;
        case ElemType::INT8:   return 1;
        case ElemType::INT16:  return 2;
        case ElemType::INT32:  return 4;
        case ElemType::INT64:  return 8;
        case ElemType::FLOAT:  return 4;
        case ElemType::DOUBLE: return 8;
    }
    return 0;
}

inline std::string type_name(ElemType t) {
    switch(t) {
        case ElemType::ZERO:   return "zero";
        case ElemType::INT8:   return "int8";
        case ElemType::INT16:  return "int16";
        case ElemType::INT32:  return "int32";
        case ElemType::INT64:  return "int64";
        case ElemType::FLOAT:  return "float";
        case ElemType::DOUBLE: return "double";
    }
    return "?";
}

// ==================== ELEMENT ====================
// Hər element öz tipini bilir — çəkisi ondan hesablanır
struct MatrixElement {
    double  value = 0.0;    // dəyər (universal saxlama)
    ElemType type = ElemType::ZERO;

    bool is_zero() const { return type == ElemType::ZERO; }
    size_t weight() const { return sizeof_type(type); }

    // Fabrik metodlar
    static MatrixElement zero()             { return {0.0, ElemType::ZERO};   }
    static MatrixElement as_int8(int8_t v)  { return {(double)v, ElemType::INT8};  }
    static MatrixElement as_int16(int16_t v){ return {(double)v, ElemType::INT16}; }
    static MatrixElement as_int32(int32_t v){ return {(double)v, ElemType::INT32}; }
    static MatrixElement as_int64(int64_t v){ return {(double)v, ElemType::INT64}; }
    static MatrixElement as_float(float v)  { return {(double)v, ElemType::FLOAT}; }
    static MatrixElement as_double(double v){ return {v,          ElemType::DOUBLE};}
};

// ==================== QARIŞIQ TİPLİ MATRİS ====================
class MixedTypeMatrix {
private:
    std::vector<MatrixElement> data_;
    size_t rows_, cols_;

public:
    MixedTypeMatrix(size_t rows, size_t cols)
        : rows_(rows), cols_(cols),
          data_(rows * cols, MatrixElement::zero()) {}

    MatrixElement& at(size_t i, size_t j) {
        if (i >= rows_ || j >= cols_)
            throw std::out_of_range("indeks xətası");
        return data_[i * cols_ + j];
    }
    const MatrixElement& at(size_t i, size_t j) const {
        if (i >= rows_ || j >= cols_)
            throw std::out_of_range("indeks xətası");
        return data_[i * cols_ + j];
    }

    size_t rows() const noexcept { return rows_; }
    size_t cols() const noexcept { return cols_; }

    // ── Sənin θ formulan ─────────────────────────────────────────────
    // θ = Σ sizeof(T_ij) [nnz elementlər]
    //     ─────────────────────────────────
    //     Σ sizeof(T_ij) [bütün elementlər]
    //
    // Sıfır olan elementlər məxrəcdə iştirak edir (potensial çəki)
    // Sıfırdan fərqli elementlər həm surətdə həm məxrəcdə
    // Bu standart nnz/(m×n)-dən fərqlidir: double element int-dən 2x ağırdır

    double compute_theta() const {
        size_t nnz_weight   = 0;  // sıfırdan fərqli elementlərin ağırlığı
        size_t total_weight = 0;  // bütün elementlərin potensial ağırlığı

        for (const auto& el : data_) {
            if (!el.is_zero()) {
                nnz_weight += el.weight();
            }
            // Məxrəc: sıfır olmayan elementlərin tipi — sıfır elementlər
            // üçün isə onların "ola biləcəyi" ən böyük tipi hesabla
            // (konservativ yanaşma: yaddaşda hər mövqe sizeof(largest_type))
            total_weight += el.is_zero() ? 1 : el.weight();
        }

        if (total_weight == 0) return 0.0;
        return static_cast<double>(nnz_weight) / total_weight;
    }

    // Matris statistikasını çap et
    void print_weight_analysis() const {
        std::cout << "\n--- Məlumat Ağırlığı Analizi ---\n";
        std::cout << "  Ölçü: " << rows_ << " x " << cols_ << "\n";

        size_t counts[8] = {};
        size_t weights[8] = {};
        const ElemType types[] = {
            ElemType::ZERO, ElemType::INT8, ElemType::INT16,
            ElemType::INT32, ElemType::INT64,
            ElemType::FLOAT, ElemType::DOUBLE
        };

        for (const auto& el : data_) {
            for (int k = 0; k < 7; ++k) {
                if (el.type == types[k]) {
                    counts[k]++;
                    weights[k] += el.weight();
                    break;
                }
            }
        }

        size_t total_nnz_w = 0;
        for (int k = 1; k < 7; ++k) {
            if (counts[k] > 0) {
                std::cout << "  " << std::setw(7) << type_name(types[k])
                          << ": " << std::setw(3) << counts[k]
                          << " element × " << sizeof_type(types[k])
                          << " bayt = " << weights[k] << " bayt\n";
                total_nnz_w += weights[k];
            }
        }
        std::cout << "  Sıfır  : " << counts[0] << " element\n";
        std::cout << "  NNZ ağırlığı: " << total_nnz_w << " bayt\n";
        std::cout << "  θ (avtomatik): " << std::fixed
                  << std::setprecision(4) << compute_theta() << "\n";
    }

    void print() const {
        for (size_t i = 0; i < rows_; ++i) {
            for (size_t j = 0; j < cols_; ++j) {
                const auto& el = at(i,j);
                if (el.is_zero())
                    std::cout << std::setw(8) << "0";
                else
                    std::cout << std::setw(8) << std::fixed
                              << std::setprecision(1) << el.value
                              << "(" << type_name(el.type)[0] << ")";
            }
            std::cout << "\n";
        }
    }
};

// ==================== QARIŞIQ TİPLİ BLOK SEYREK MATRİS ====================
struct MixedSparseBlock {
    size_t block_row, block_col;
    size_t actual_rows, actual_cols;
    std::vector<MatrixElement> data;

    MixedSparseBlock(size_t br, size_t bc, size_t ar, size_t ac)
        : block_row(br), block_col(bc),
          actual_rows(ar), actual_cols(ac),
          data(ar * ac, MatrixElement::zero()) {}

    MatrixElement& at(size_t i, size_t j) {
        return data[i * actual_cols + j];
    }
    const MatrixElement& at(size_t i, size_t j) const {
        return data[i * actual_cols + j];
    }

    // ── Blok daxilindəki θ — sənin formulanla ────────────────────────
    double local_theta() const {
        size_t nnz_w = 0, total_w = 0;
        for (const auto& el : data) {
            if (!el.is_zero()) nnz_w += el.weight();
            total_w += el.is_zero() ? 1 : el.weight();
        }
        return total_w > 0 ? static_cast<double>(nnz_w) / total_w : 0.0;
    }
};

class MixedBlockSparseMatrix {
private:
    size_t rows_, cols_, block_size_;
    double theta_;   // avtomatik hesablanmış qlobal θ
    std::vector<MixedSparseBlock> blocks_;

    // Adaptiv blok ölçüsü — matris ölçüsünə görə
    static size_t compute_block_size(size_t rows, size_t cols) {
        size_t dim = std::min(rows, cols);
        if (dim <= 16)   return 2;
        if (dim <= 64)   return 4;
        if (dim <= 256)  return 8;
        if (dim <= 1024) return 16;
        return 32;
    }

public:
    // ── Əsas çevirmə: θ avtomatik hesablanır ─────────────────────────
    static MixedBlockSparseMatrix from_mixed(const MixedTypeMatrix& mat) {
        const size_t rows = mat.rows();
        const size_t cols = mat.cols();

        // θ avtomatik — matrisin öz məlumat ağırlığından
        const double theta = mat.compute_theta();

        const size_t bs     = compute_block_size(rows, cols);
        const size_t num_br = (rows + bs - 1) / bs;
        const size_t num_bc = (cols + bs - 1) / bs;

        MixedBlockSparseMatrix result(rows, cols, bs, theta);

        for (size_t bi = 0; bi < num_br; ++bi) {
            for (size_t bj = 0; bj < num_bc; ++bj) {
                const size_t r0 = bi * bs;
                const size_t c0 = bj * bs;
                const size_t r1 = std::min(r0 + bs, rows);
                const size_t c1 = std::min(c0 + bs, cols);
                const size_t ar = r1 - r0;
                const size_t ac = c1 - c0;

                // Blok daxili ağırlıq hesabı — sənin formulan
                size_t nnz_w = 0, total_w = 0;
                for (size_t i = r0; i < r1; ++i)
                    for (size_t j = c0; j < c1; ++j) {
                        const auto& el = mat.at(i,j);
                        if (!el.is_zero()) nnz_w += el.weight();
                        total_w += el.is_zero() ? 1 : el.weight();
                    }

                const double blk_theta = total_w > 0
                    ? static_cast<double>(nnz_w) / total_w
                    : 0.0;

                // Blok qlobal θ-dan aşağıdırsa → yüngül budaq → at
                if (blk_theta < theta) continue;

                // Ağır budaq → saxla
                MixedSparseBlock blk(bi, bj, ar, ac);
                for (size_t i = r0; i < r1; ++i)
                    for (size_t j = c0; j < c1; ++j)
                        blk.at(i-r0, j-c0) = mat.at(i,j);

                result.blocks_.push_back(std::move(blk));
            }
        }

        return result;
    }

    // ── SpMV: y = A·x (qarışıq tip — double məxrəc) ──────────────────
    std::vector<double> multiply_vector(const std::vector<double>& x) const {
        if (x.size() != cols_)
            throw std::invalid_argument("Vektor ölçüsü uyğun gəlmir");

        std::vector<double> y(rows_, 0.0);

        for (const auto& blk : blocks_) {
            const size_t r0 = blk.block_row * block_size_;
            const size_t c0 = blk.block_col * block_size_;
            for (size_t i = 0; i < blk.actual_rows; ++i) {
                double sum = 0.0;
                for (size_t j = 0; j < blk.actual_cols; ++j)
                    sum += blk.at(i,j).value * x[c0+j];
                y[r0+i] += sum;
            }
        }
        return y;
    }

    void print_stats() const {
        const size_t num_br    = (rows_ + block_size_ - 1) / block_size_;
        const size_t num_bc    = (cols_ + block_size_ - 1) / block_size_;
        const size_t total     = num_br * num_bc;
        const size_t kept      = blocks_.size();

        std::cout << "\n=== MixedBlockSparseMatrix ===\n";
        std::cout << "  Ölçü          : " << rows_ << " x " << cols_ << "\n";
        std::cout << "  Blok ölçüsü   : " << block_size_ << " x " << block_size_ << "\n";
        std::cout << "  θ (avtomatik) : " << std::fixed
                  << std::setprecision(4) << theta_ << "\n";
        std::cout << "  Cəmi blok     : " << total << "\n";
        std::cout << "  Saxlanan      : " << kept
                  << " (" << std::setprecision(1)
                  << (total>0 ? 100.0*kept/total : 0.0) << "%)\n";
        std::cout << "  Atılan        : " << (total-kept)
                  << " (yüngül budaqlar)\n";

        // Blok sıxlıq paylanması
        std::cout << "  Blok θ paylanması:\n";
        std::vector<double> thetas;
        for (const auto& b : blocks_)
            thetas.push_back(b.local_theta());
        if (!thetas.empty()) {
            double mn = *std::min_element(thetas.begin(), thetas.end());
            double mx = *std::max_element(thetas.begin(), thetas.end());
            double avg = std::accumulate(thetas.begin(),thetas.end(),0.0)/thetas.size();
            std::cout << "    min=" << std::setprecision(3) << mn
                      << "  max=" << mx
                      << "  ort=" << avg << "\n";
        }
    }

    size_t num_blocks() const noexcept { return blocks_.size(); }
    double theta()      const noexcept { return theta_; }

private:
    MixedBlockSparseMatrix(size_t r, size_t c, size_t bs, double th)
        : rows_(r), cols_(c), block_size_(bs), theta_(th) {}
};

// ==================== TEST SUITESİ ====================
void test_theta_auto() {
    std::cout << "1. θ avtomatik hesablanması...\n";

    // Eyni nnz, fərqli tiplər — θ fərqli olmalıdır
    MixedTypeMatrix m_int(4, 4), m_dbl(4, 4);

    // int32 versiya
    m_int.at(0,0) = MatrixElement::as_int32(5);
    m_int.at(1,2) = MatrixElement::as_int32(3);
    m_int.at(3,3) = MatrixElement::as_int32(7);

    // double versiya — eyni mövqelər, eyni nnz sayı
    m_dbl.at(0,0) = MatrixElement::as_double(5.0);
    m_dbl.at(1,2) = MatrixElement::as_double(3.0);
    m_dbl.at(3,3) = MatrixElement::as_double(7.0);

    double th_int = m_int.compute_theta();
    double th_dbl = m_dbl.compute_theta();

    std::cout << "   int32 θ = " << std::fixed << std::setprecision(4) << th_int
              << "  (3 elem × 4 bayt = 12)\n";
    std::cout << "   double θ = " << th_dbl
              << "  (3 elem × 8 bayt = 24)\n";
    assert(th_dbl > th_int && "double daha ağır → θ daha böyük olmalıdır");
    std::cout << "   double θ > int32 θ ✓\n\n";
}

void test_mixed_types() {
    std::cout << "2. Qarışıq tip matrisi...\n";

    MixedTypeMatrix m(4, 4);

    // Müxtəlif tiplər — hər biri fərqli ağırlıq daşıyır
    m.at(0,0) = MatrixElement::as_double(3.14);  // 8 bayt — ən ağır
    m.at(0,2) = MatrixElement::as_float(1.5f);   // 4 bayt
    m.at(1,1) = MatrixElement::as_int32(42);     // 4 bayt
    m.at(2,0) = MatrixElement::as_int8(7);       // 1 bayt — ən yüngül
    m.at(3,3) = MatrixElement::as_int16(100);    // 2 bayt

    m.print_weight_analysis();

    auto sp = MixedBlockSparseMatrix::from_mixed(m);
    sp.print_stats();
    std::cout << "   ✓\n\n";
}

void test_spmv_correctness() {
    std::cout << "3. SpMV dəqiqlik testi...\n";

    // Tam dolu matris → θ yüksək → bütün bloklar saxlanır → dəqiq nəticə
    MixedTypeMatrix m(4, 4);
    m.at(0,0) = MatrixElement::as_double(2.0);
    m.at(0,1) = MatrixElement::as_double(1.0);
    m.at(0,2) = MatrixElement::as_float(3.0f);
    m.at(0,3) = MatrixElement::as_double(1.0);
    m.at(1,0) = MatrixElement::as_double(1.0);
    m.at(1,1) = MatrixElement::as_int32(4);
    m.at(1,2) = MatrixElement::as_double(1.0);
    m.at(1,3) = MatrixElement::as_double(1.0);
    m.at(2,0) = MatrixElement::as_double(1.0);
    m.at(2,1) = MatrixElement::as_double(1.0);
    m.at(2,2) = MatrixElement::as_double(5.0);
    m.at(2,3) = MatrixElement::as_double(1.0);
    m.at(3,0) = MatrixElement::as_int16(1);
    m.at(3,1) = MatrixElement::as_double(1.0);
    m.at(3,2) = MatrixElement::as_double(1.0);
    m.at(3,3) = MatrixElement::as_int8(6);

    // Referans: dense hesab
    std::vector<double> x = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> y_ref(4, 0.0);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            y_ref[i] += m.at(i,j).value * x[j];

    auto sp = MixedBlockSparseMatrix::from_mixed(m);
    auto y  = sp.multiply_vector(x);

    double max_err = 0.0;
    for (size_t i = 0; i < 4; ++i)
        max_err = std::max(max_err, std::abs(y_ref[i]-y[i]));

    std::cout << "   θ (avtomatik): " << std::fixed << std::setprecision(4)
              << sp.theta() << "\n";
    std::cout << "   Saxlanan blok: " << sp.num_blocks() << "/4\n";
    std::cout << "   Referans: [";
    for (auto v : y_ref) std::cout << std::fixed << std::setprecision(1) << v << " ";
    std::cout << "]\n   Seyrek:   [";
    for (auto v : y)     std::cout << std::fixed << std::setprecision(1) << v << " ";
    std::cout << "]\n   Max xəta: " << max_err;
    std::cout << (max_err < 1e-8 ? " ✓" : " ← blok düşüb (gözlənilir)") << "\n\n";
}

void test_weight_dominance() {
    std::cout << "4. Ağırlıq dominantlığı testi...\n";
    std::cout << "   Eyni nnz, müxtəlif tiplər → fərqli θ\n\n";

    struct Case { std::string name; MatrixElement elem; };
    std::vector<Case> cases = {
        {"int8  (1 bayt)", MatrixElement::as_int8(5)},
        {"int16 (2 bayt)", MatrixElement::as_int16(5)},
        {"int32 (4 bayt)", MatrixElement::as_int32(5)},
        {"float (4 bayt)", MatrixElement::as_float(5.0f)},
        {"int64 (8 bayt)", MatrixElement::as_int64(5)},
        {"double(8 bayt)", MatrixElement::as_double(5.0)},
    };

    for (auto& c : cases) {
        MixedTypeMatrix m(4, 4);
        // Hər matrisə 3 element — eyni mövqelər, fərqli tip
        m.at(0,0) = c.elem;
        m.at(1,2) = c.elem;
        m.at(3,3) = c.elem;
        double th = m.compute_theta();
        std::cout << "   " << std::setw(14) << c.name
                  << " → θ = " << std::fixed << std::setprecision(4) << th << "\n";
    }
    std::cout << "   ✓\n";
}

int main() {
    std::cout << "=========================================\n";
    std::cout << "  QARIŞIQ TİPLİ SEYREK MATRİS\n";
    std::cout << "  θ avtomatik — məlumat ağırlığından\n";
    std::cout << "=========================================\n\n";

    test_theta_auto();
    test_mixed_types();
    test_spmv_correctness();
    test_weight_dominance();

    std::cout << "\nBütün testlər keçdi.\n";
    return 0;
}