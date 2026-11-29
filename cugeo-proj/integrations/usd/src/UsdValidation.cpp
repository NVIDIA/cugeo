// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "UsdValidation.h"

#include <pxr/pxr.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdValidation/usdUtilsValidators/validatorTokens.h>
#include <pxr/usdValidation/usdValidation/context.h>
#include <pxr/usdValidation/usdValidation/error.h>
#include <pxr/usdValidation/usdValidation/registry.h>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

PXR_NAMESPACE_USING_DIRECTIVE

namespace cugeo_proj_usd::detail
{
namespace
{

std::string hashRuleNames(const UsdValidationValidatorMetadataVector& metadata)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const UsdValidationValidatorMetadata& rule : metadata)
    {
        const std::string& name = rule.name.GetString();
        for (const unsigned char byte : name)
        {
            hash ^= byte;
            hash *= UINT64_C(1099511628211);
        }
        hash ^= static_cast<unsigned char>('\n');
        hash *= UINT64_C(1099511628211);
    }
    std::ostringstream value;
    value << std::hex << std::setw(16) << std::setfill('0') << hash;
    return value.str();
}

} // namespace

struct StrictUsdValidator::Impl
{
    Impl()
    {
        UsdValidationRegistry& registry = UsdValidationRegistry::GetInstance();
        metadata = registry.GetAllValidatorMetadata();
        metadata.erase(
            std::remove_if(
                metadata.begin(),
                metadata.end(),
                [](const UsdValidationValidatorMetadata& rule) {
                    return rule.name == UsdUtilsValidatorNameTokens->rootPackageValidator;
                }
            ),
            metadata.end()
        );
        std::sort(
            metadata.begin(),
            metadata.end(),
            [](const UsdValidationValidatorMetadata& left,
               const UsdValidationValidatorMetadata& right) {
                return left.name < right.name;
            }
        );
        if (metadata.empty())
        {
            throw std::runtime_error(
                "OpenUSD strict validation discovered no validators; configure "
                "PXR_PLUGINPATH_NAME with the pinned OpenUSD validation plugin tree"
            );
        }
        profile.ruleCount = metadata.size();
        profile.sortedRuleNamesFnv1a64 = hashRuleNames(metadata);
        context = std::make_unique<UsdValidationContext>(metadata);
    }

    UsdValidationValidatorMetadataVector metadata;
    UsdValidationProfile profile;
    std::unique_ptr<UsdValidationContext> context;
};

StrictUsdValidator::StrictUsdValidator() : impl_(std::make_unique<Impl>()) {}

StrictUsdValidator::~StrictUsdValidator() = default;
StrictUsdValidator::StrictUsdValidator(StrictUsdValidator&&) noexcept = default;
StrictUsdValidator& StrictUsdValidator::operator=(StrictUsdValidator&&) noexcept = default;

const UsdValidationProfile& StrictUsdValidator::profile() const noexcept
{
    return impl_->profile;
}

void StrictUsdValidator::validate(const std::filesystem::path& assetPath) const
{
    const UsdStageRefPtr stage = UsdStage::Open(assetPath.string());
    if (!stage)
    {
        throw std::runtime_error(
            "OpenUSD strict validation could not open stage: " + assetPath.string()
        );
    }

    const UsdValidationErrorVector errors = impl_->context->Validate(stage);
    std::size_t failingCount = 0;
    std::string firstFailure;
    for (const UsdValidationError& error : errors)
    {
        if (error.GetType() != UsdValidationErrorType::Error &&
            error.GetType() != UsdValidationErrorType::Warn)
        {
            continue;
        }
        ++failingCount;
        if (firstFailure.empty())
        {
            firstFailure = error.GetErrorAsString();
        }
    }
    if (failingCount != 0)
    {
        throw std::runtime_error(
            "OpenUSD strict validation rejected " + assetPath.string() + " with " +
            std::to_string(failingCount) + " error(s) or warning(s): " + firstFailure
        );
    }
}

} // namespace cugeo_proj_usd::detail
