#pragma once
#include <cmath>
#include <gtest/gtest.h>

inline ::testing::AssertionResult tensor_is_finite(const float* values, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(values[i]))
            return ::testing::AssertionFailure() << "non-finite value at index " << i;
    }
    return ::testing::AssertionSuccess();
}
