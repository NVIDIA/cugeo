// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "UsdValidation.h"

#include <pxr/pxr.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/xform.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

namespace
{

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: " << argv[0]
                  << " VALID_ASSET [VALID_ASSET...] INVALID_ASSET\n";
        return 2;
    }
    try
    {
        cugeo_proj_usd::detail::StrictUsdValidator validator;
        const cugeo_proj_usd::detail::UsdValidationProfile& profile = validator.profile();
        if (profile.ruleCount == 0 || profile.sortedRuleNamesFnv1a64.size() != 16)
        {
            fail("strict validator did not expose a nonempty deterministic rule profile");
        }
        for (int index = 1; index < argc - 1; ++index)
        {
            validator.validate(argv[index]);
        }

        const std::filesystem::path invalidPath = std::filesystem::absolute(argv[argc - 1]);
        std::filesystem::remove(invalidPath);
        const UsdStageRefPtr invalid = UsdStage::CreateNew(invalidPath.string());
        if (!invalid || !UsdGeomXform::Define(invalid, SdfPath("/NoDefaultPrim")) ||
            !invalid->GetRootLayer()->Save())
        {
            fail("could not create the invalid validation fixture");
        }
        bool rejected = false;
        try
        {
            validator.validate(invalidPath);
        }
        catch (const std::runtime_error& error)
        {
            const std::string message = error.what();
            rejected = message.find("error(s) or warning(s)") != std::string::npos;
        }
        if (!rejected)
        {
            fail("strict validation accepted a stage without a default prim or metrics");
        }
        std::filesystem::remove(invalidPath);
        std::cout << "OpenUSD strict validation profile: " << profile.ruleCount
                  << " rules, fnv1a64=" << profile.sortedRuleNamesFnv1a64 << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "OpenUSD validation smoke failure: " << error.what() << '\n';
        return 1;
    }
}
