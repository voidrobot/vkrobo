// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vkrobo {

// Generates the first `count` prime numbers dynamically (no 16-DoF cap; bounded against DoS).
inline std::vector<int> generate_primes(int count) {
  constexpr int kMaxGeneratedPrimes = 4096;
  if (count > kMaxGeneratedPrimes) {
    throw std::invalid_argument("generate_primes: count exceeds maximum bound (4096)");
  }
  std::vector<int> primes;
  if (count <= 0) return primes;
  primes.reserve(static_cast<std::size_t>(count));
  int candidate = 2;
  while (static_cast<int>(primes.size()) < count) {
    bool is_prime = true;
    for (int p : primes) {
      if (p * p > candidate) break;
      if (candidate % p == 0) {
        is_prime = false;
        break;
      }
    }
    if (is_prime) {
      primes.push_back(candidate);
    }
    ++candidate;
  }
  return primes;
}

// Radical inverse in base `base` for deterministic Halton quasi-random sequences.
inline float halton_radical_inverse(int index, int base) noexcept {
  if (base < 2 || index <= 0) return 0.0f;
  float f = 1.0f;
  float r = 0.0f;
  int i = index;
  while (i > 0) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(i % base);
    i /= base;
  }
  return r;
}

}  // namespace vkrobo
