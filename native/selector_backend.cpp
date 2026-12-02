#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static int64_t count_agreement(const int32_t* first, const int32_t* second, int samples) {
    int64_t count = 0;
    for (int i = 0; i < samples; ++i) {
        count += first[i] == second[i];
    }
    return count;
}

EXPORT void accumulate_agreement(const int32_t* predictions, const int32_t* candidates,
                                 int samples, int num_candidates, int selected,
                                 int64_t* agreement) {
    const auto* previous = predictions + std::size_t(selected) * samples;
    for (int j = 0; j < num_candidates; ++j) {
        const int candidate = candidates[j];
        const auto* labels = predictions + std::size_t(candidate) * samples;
        agreement[candidate] += count_agreement(previous, labels, samples);
    }
}

static int build_vote_loss(const int32_t* counts, const int32_t* truth, int samples,
                           int classes, std::vector<int>& boundary, uint8_t* loss) {
    boundary.clear();
    int fixed_errors = 0;
    for (int i = 0; i < samples; ++i) {
        int winner = 0;
        int best = counts[i];
        int runner_up = -2;
        for (int c = 1; c < classes; ++c) {
            const int votes = counts[std::size_t(c) * samples + i];
            if (votes > best) {
                runner_up = best;
                best = votes;
                winner = c;
            } else {
                runner_up = std::max(votes, runner_up);
            }
        }
        if (best - runner_up > 1) {
            fixed_errors += winner != truth[i];
            continue;
        }
        // Each candidate contributes one vote. Store the loss once for each possible vote.
        auto* sample_loss = loss + boundary.size() * classes;
        boundary.push_back(i);
        for (int c = 0; c < classes; ++c) {
            const int after = counts[std::size_t(c) * samples + i] + 1;
            const bool wins = after > best || (after == best && c < winner);
            sample_loss[c] = (wins ? c : winner) != truth[i];
        }
    }
    return fixed_errors;
}

static int count_addition_errors(const int32_t* labels, const std::vector<int>& boundary,
                                 const uint8_t* loss, int classes, int fixed_errors) {
    int error = fixed_errors;
    for (const int i : boundary) {
        error += loss[labels[i]];
        loss += classes;
    }
    return error;
}

EXPORT void vote_addition_errors(const int32_t* counts, const int32_t* predictions,
                                 const int32_t* truth, const int32_t* candidates,
                                 int samples, int classes, int num_candidates,
                                 int32_t* errors) {
    std::vector<int> boundary;
    boundary.reserve(samples);
    std::vector<uint8_t> loss(std::size_t(samples) * classes);
    const int fixed_errors = build_vote_loss(counts, truth, samples, classes, boundary, loss.data());
    for (int j = 0; j < num_candidates; ++j) {
        const auto* labels = predictions + std::size_t(candidates[j]) * samples;
        errors[j] = count_addition_errors(labels, boundary, loss.data(), classes, fixed_errors);
    }
}

EXPORT int drep_selection_path(const int32_t* predictions, const int32_t* truth,
                               const int32_t* shortlist_sizes, int models, int samples,
                               int classes, int limit, int natural_stop, int threads,
                               int32_t* trace, double* reached, int32_t* actual_threads) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    std::vector<int32_t> counts(std::size_t(samples) * classes);
    std::vector<int64_t> agreement(models);
    std::vector<int32_t> candidates(models), shortlist(models), errors(models);
    std::iota(candidates.begin(), candidates.end(), 0);
    std::vector<int> boundary;
    boundary.reserve(samples);
    std::vector<uint8_t> loss(std::size_t(samples) * classes);
    int available = models;
    int considered = models;
    int fixed_errors = 0;
    int previous = -1;
    int current_error = samples;
    int accepted = 0;
    bool stopped = false;

    // Candidate scoring is independent. A single thread commits each choice before the next round.
    #pragma omp parallel if(threads > 1) num_threads(threads)
    {
        #pragma omp single
        {
            *actual_threads = omp_get_num_threads();
        }
        for (int round = 0; round < limit; ++round) {
            if (round > 0) {
                const auto* last = predictions + std::size_t(previous) * samples;
                #pragma omp for schedule(static)
                for (int j = 0; j < available; ++j) {
                    const int candidate = candidates[j];
                    const auto* labels = predictions + std::size_t(candidate) * samples;
                    agreement[candidate] += count_agreement(last, labels, samples);
                }
            }
            #pragma omp single
            {
                std::copy_n(candidates.begin(), available, shortlist.begin());
                if (round > 0) {
                    considered = shortlist_sizes[round];
                    const auto by_agreement = [&agreement](int a, int b) {
                        return agreement[a] == agreement[b] ? a < b : agreement[a] < agreement[b];
                    };
                    std::partial_sort(shortlist.begin(), shortlist.begin() + considered,
                                      shortlist.begin() + available, by_agreement);
                }
                fixed_errors = build_vote_loss(counts.data(), truth, samples, classes, boundary, loss.data());
            }
            #pragma omp for schedule(static)
            for (int j = 0; j < considered; ++j) {
                const auto* labels = predictions + std::size_t(shortlist[j]) * samples;
                errors[j] = count_addition_errors(labels, boundary, loss.data(), classes, fixed_errors);
            }
            #pragma omp single
            {
                int best = 0;
                for (int j = 1; j < considered; ++j) {
                    if (errors[j] < errors[best] || (errors[j] == errors[best] && shortlist[j] < shortlist[best])) {
                        best = j;
                    }
                }
                stopped = natural_stop && round > 0 && errors[best] >= current_error;
                if (!stopped) {
                    previous = shortlist[best];
                    current_error = errors[best];
                    const auto* labels = predictions + std::size_t(previous) * samples;
                    for (int i = 0; i < samples; ++i) {
                        ++counts[std::size_t(labels[i]) * samples + i];
                    }
                    auto* row = trace + std::size_t(round) * 4;
                    row[0] = previous;
                    row[1] = current_error;
                    row[2] = considered;
                    row[3] = available;
                    const auto position = std::lower_bound(candidates.begin(), candidates.begin() + available, previous);
                    std::move(position + 1, candidates.begin() + available, position);
                    --available;
                    ++accepted;
                    reached[round] = std::chrono::duration<double>(Clock::now() - start).count();
                }
            }
            if (stopped) {
                break;
            }
        }
    }
    return accepted;
}

EXPORT void mutual_information_lookup(const int32_t* predictions, const int32_t* reference,
                                      const int32_t* candidates, const double* marginals,
                                      const double* count_log, int samples, int classes,
                                      int reference_classes, int num_candidates,
                                      double reference_marginal, double log_samples,
                                      double* scores) {
    std::vector<int> joint(std::size_t(classes) * reference_classes);
    for (int j = 0; j < num_candidates; ++j) {
        const int candidate = candidates[j];
        const auto* labels = predictions + std::size_t(candidate) * samples;
        std::fill(joint.begin(), joint.end(), 0);
        for (int i = 0; i < samples; ++i) {
            ++joint[std::size_t(labels[i]) * reference_classes + reference[i]];
        }
        double joint_sum = 0.0;
        for (const int count : joint) {
            joint_sum += count_log[count];
        }
        const double score = log_samples + (joint_sum - marginals[candidate] - reference_marginal) / samples;
        scores[j] = std::max(0.0, score);
    }
}

EXPORT void update_residual_coverage(const uint8_t* correct, const int32_t* truth,
                                    const int32_t* candidates, const int32_t* changed,
                                    const int8_t* delta, int samples, int classes,
                                    int num_candidates, int num_changed, int32_t* coverage) {
    for (int j = 0; j < num_candidates; ++j) {
        const int candidate = candidates[j];
        const auto* model = correct + std::size_t(candidate) * samples;
        auto* counts = coverage + std::size_t(candidate) * classes;
        for (int i = 0; i < num_changed; ++i) {
            const int sample = changed[i];
            counts[truth[sample]] += delta[i] * model[sample];
        }
    }
}

static int count_bits(uint64_t word) {
    word -= (word >> 1) & 0x5555555555555555ULL;
    word = (word & 0x3333333333333333ULL) + ((word >> 2) & 0x3333333333333333ULL);
    word = (word + (word >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((word * 0x0101010101010101ULL) >> 56);
}

EXPORT void bitset_residual_coverage(const uint64_t* masks, const uint64_t* residual,
                                     const int32_t* candidates, const int32_t* offsets,
                                     int classes, int num_candidates, int32_t* coverage) {
    const int words = offsets[classes];
    for (int j = 0; j < num_candidates; ++j) {
        const auto* mask = masks + std::size_t(candidates[j]) * words;
        for (int c = 0; c < classes; ++c) {
            int count = 0;
            for (int i = offsets[c]; i < offsets[c + 1]; ++i) {
                count += count_bits(mask[i] & residual[i]);
            }
            coverage[std::size_t(j) * classes + c] = count;
        }
    }
}
