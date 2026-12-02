#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT void residual_counts(const uint8_t* correct, const int32_t* truth,
                                        const int32_t* candidates, const int32_t* residual,
                                        int samples, int classes, int num_candidates,
                                        int num_residual, int32_t* output) {
    for (int j = 0; j < num_candidates; ++j) {
        const auto* model = correct + std::size_t(candidates[j]) * samples;
        auto* covered = output + std::size_t(j) * classes;
        for (int i = 0; i < num_residual; ++i) {
            const int sample = residual[i];
            covered[truth[sample]] += model[sample];
        }
    }
}

extern "C" EXPORT void residual_totals(const uint8_t* correct, const int32_t* candidates,
                                        const int32_t* residual, int samples, int num_candidates,
                                        int num_residual, int32_t* output) {
    for (int j = 0; j < num_candidates; ++j) {
        const auto* model = correct + std::size_t(candidates[j]) * samples;
        int total = 0;
        for (int i = 0; i < num_residual; ++i) {
            total += model[residual[i]];
        }
        output[j] = total;
    }
}

extern "C" EXPORT void drep_agreement(const int32_t* counts, const int32_t* predictions,
                                       const int32_t* candidates, int samples, int num_candidates,
                                       int64_t* output) {
    for (int j = 0; j < num_candidates; ++j) {
        const auto* labels = predictions + std::size_t(candidates[j]) * samples;
        int64_t agreement = 0;
        for (int i = 0; i < samples; ++i) {
            agreement += counts[std::size_t(labels[i]) * samples + i];
        }
        output[j] = agreement;
    }
}

extern "C" EXPORT void addition_errors(const int32_t* counts, const int32_t* predictions,
                                        const int32_t* target, const int32_t* candidates,
                                        int samples, int classes, int num_candidates, int32_t* output) {
    struct Boundary {
        int sample, winner, votes;
    };
    std::vector<Boundary> boundary;
    boundary.reserve(samples);
    int fixed_errors = 0;
    for (int i = 0; i < samples; ++i) {
        int winner = 0, best = counts[i], second = -2;
        for (int c = 1; c < classes; ++c) {
            const int votes = counts[std::size_t(c) * samples + i];
            if (votes > best) {
                second = best;
                winner = c;
                best = votes;
            } else if (votes > second) {
                second = votes;
            }
        }
        if (best - second <= 1) {
            boundary.push_back({i, winner, best});
        } else {
            fixed_errors += winner != target[i];
        }
    }
    for (int j = 0; j < num_candidates; ++j) {
        const auto* labels = predictions + std::size_t(candidates[j]) * samples;
        int errors = fixed_errors;
        for (const auto& row : boundary) {
            const int label = labels[row.sample];
            const int score = counts[std::size_t(label) * samples + row.sample] + 1;
            const bool wins = score > row.votes || (score == row.votes && label < row.winner);
            errors += (wins ? label : row.winner) != target[row.sample];
        }
        output[j] = errors;
    }
}
