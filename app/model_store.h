// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

struct PulledModelArtifact {
    std::string repo;
    std::string role;
    std::filesystem::path path;
    bool cached = false;
};

// Called with the bytes present so far and the total size of everything a pull fetches,
// at most about four times per second while downloading.
using PullProgressCallback = std::function<void(uint64_t downloaded_bytes, uint64_t total_bytes)>;

std::filesystem::path resolve_indexed_model_file(
    const std::string& reference, const std::string& role, const std::string& description);
std::filesystem::path resolve_indexed_model_directory(
    const std::string& reference, const std::string& role, const std::string& description);

std::vector<PulledModelArtifact> pull_indexed_model(
    const std::string& repo, const PullProgressCallback& progress = {});
struct RemovedModelFiles {
    std::vector<std::filesystem::path> paths;
    uint64_t bytes = 0;
};

// Removes the cached artifacts of one index entry (not its companions). Nothing to remove
// is not an error.
RemovedModelFiles remove_indexed_model(const std::string& repo);
std::string indexed_models_json();
std::string indexed_models_text();
std::filesystem::path model_downloader_executable();
