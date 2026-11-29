// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace cugeo_proj_usd::detail
{

struct UsdValidationProfile
{
    std::size_t ruleCount = 0;
    std::string sortedRuleNamesFnv1a64;
};

// Matches usdchecker --strict for an ordinary stage: all discovered OpenUSD
// validators are selected except the root-package-only validator, and both
// errors and warnings fail validation. Plugin discovery is intentionally left
// to OpenUSD's configured PXR_PLUGINPATH_NAME.
class StrictUsdValidator
{
public:
    StrictUsdValidator();
    ~StrictUsdValidator();

    StrictUsdValidator(const StrictUsdValidator&) = delete;
    StrictUsdValidator& operator=(const StrictUsdValidator&) = delete;
    StrictUsdValidator(StrictUsdValidator&&) noexcept;
    StrictUsdValidator& operator=(StrictUsdValidator&&) noexcept;

    const UsdValidationProfile& profile() const noexcept;
    void validate(const std::filesystem::path& assetPath) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cugeo_proj_usd::detail
