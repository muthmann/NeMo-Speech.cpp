// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_util.h"
#include "commands.h"
#include "json.h"
#include "model_store.h"
#include "model_utils.h"

namespace {
namespace fs = std::filesystem;
using nemo_speech::json::Value;

void
print_json_line(const Value& value) {
    static std::mutex output_mutex;
    std::lock_guard<std::mutex> lock(output_mutex);
    std::printf("%s\n", value.dump().c_str());
    std::fflush(stdout);
}

// --progress-json: one JSON object per line on stdout, for programs that show a progress bar.
int
run_pull_progress(const std::string& repo) {
    try {
        const auto artifacts =
            pull_indexed_model(repo, [&](uint64_t downloaded_bytes, uint64_t total_bytes) {
                Value event(Value::Object{});
                event["event"] = "progress";
                event["name"] = repo;
                event["downloaded_bytes"] = static_cast<double>(downloaded_bytes);
                event["total_bytes"] = static_cast<double>(total_bytes);
                print_json_line(event);
            });
        Value event(Value::Object{});
        event["event"] = "done";
        event["name"] = repo;
        event["path"] = artifacts.front().path.u8string();
        bool cached = true;
        for (const auto& artifact : artifacts) cached = cached && artifact.cached;
        event["cached"] = cached;
        print_json_line(event);
        return kCliExitSuccess;
    }
    catch (const std::exception& error) {
        const auto kind = cli_error_kind(error);
        Value event(Value::Object{});
        event["event"] = "error";
        event["name"] = repo;
        event["message"] = std::string(error.what());
        event["type"] = kind.type;
        event["exit_code"] = kind.exit_code;
        print_json_line(event);
        return print_cli_exception("model pull", error);
    }
}

int
run_pull(const std::vector<std::string>& arguments) {
    std::string repo;
    bool progress_json = false;
    for (const auto& argument : arguments) {
        if (argument == "--progress-json")
            progress_json = true;
        else if (!argument.empty() && argument.front() == '-')
            throw std::invalid_argument("unknown pull option: " + argument);
        else if (repo.empty())
            repo = argument;
        else
            throw std::invalid_argument("pull accepts one indexed model");
    }
    if (repo.empty())
        throw std::invalid_argument("pull requires one indexed model name or repository");
    if (progress_json)
        return run_pull_progress(repo);

    const auto artifacts = pull_indexed_model(repo);
    if (cli_json()) {
        Value result(Value::Object{});
        result["repo"] = repo;
        Value::Array values;
        for (const auto& artifact : artifacts) {
            Value value(Value::Object{});
            value["repo"] = artifact.repo;
            value["role"] = artifact.role;
            value["path"] = artifact.path.u8string();
            value["cached"] = artifact.cached;
            values.emplace_back(std::move(value));
        }
        result["artifacts"] = std::move(values);
        std::printf("%s\n", result.dump(2).c_str());
    } else {
        for (const auto& artifact : artifacts)
            std::printf(
                "%s\t%s\t%s\n", artifact.repo.c_str(), artifact.role.c_str(),
                artifact.path.u8string().c_str());
    }
    return kCliExitSuccess;
}

int
run_remove(const std::string& repo) {
    const auto removed = remove_indexed_model(repo);
    if (cli_json()) {
        Value result(Value::Object{});
        result["name"] = repo;
        Value::Array paths;
        for (const auto& path : removed.paths) paths.emplace_back(path.u8string());
        result["removed"] = std::move(paths);
        result["freed_bytes"] = static_cast<double>(removed.bytes);
        std::printf("%s\n", result.dump(2).c_str());
    } else if (removed.paths.empty()) {
        if (!cli_quiet())
            std::fprintf(stderr, "nothing to remove for %s\n", repo.c_str());
    } else {
        for (const auto& path : removed.paths)
            std::printf("removed\t%s\n", path.u8string().c_str());
    }
    return kCliExitSuccess;
}

int
run_model(int argc, char** argv) {
    if (argc == 0 || is_help_argument(argv[0])) {
        print_model_help("nemo-speech");
        return 0;
    }
    const std::string action = argv[0];
    if (action == "list") {
        if (argc != 1)
            throw std::invalid_argument("model list does not accept arguments");
        const std::string result = cli_json() ? indexed_models_json() : indexed_models_text();
        std::fwrite(result.data(), 1, result.size(), stdout);
        return kCliExitSuccess;
    }
    if (action == "pull")
        return run_pull(std::vector<std::string>(argv + 1, argv + argc));
    if (action == "rm") {
        if (argc != 2)
            throw std::invalid_argument("model rm requires one indexed model");
        return run_remove(argv[1]);
    }
    if (action != "info")
        throw std::invalid_argument("unknown model action: " + action);
    if (argc != 2)
        throw std::invalid_argument("model info requires one local GGUF file");

    const fs::path path = require_model_file(argv[1], "model");
    const auto result = Value::parse(inspect_gguf_json(path));
    std::printf("%s\n", result.dump(2).c_str());
    return result.at("runtime_compatible").boolean() ? kCliExitSuccess : kCliExitUnsupportedFeature;
}

}  // namespace

void
print_model_help(const char* program) {
    std::printf(
        "Usage: %s model <action> [arguments]\n\n"
        "Actions:\n"
        "  list             List indexed models, their roles and download state\n"
        "  pull REPO        Download and verify an indexed model\n"
        "    --progress-json  Report progress as JSON lines on stdout\n"
        "  rm REPO          Remove the downloaded files of an indexed model\n"
        "  info FILE        Inspect a local GGUF file\n\n"
        "REPO is an indexed name (as in 'model list') or Hugging Face repository.\n"
        "Models are cached under the platform user cache directory. Override it\n"
        "with NEMO_SPEECH_MODEL_DIR. Downloads require curl on PATH.\n",
        program);
}

int
command_model(int argc, char** argv) {
    try {
        return run_model(argc, argv);
    }
    catch (const std::exception& error) {
        return print_cli_exception("model", error);
    }
}

int
command_pull(int argc, char** argv) {
    try {
        if (argc > 0 && is_help_argument(argv[0])) {
            std::printf("Usage: nemo-speech pull REPO [--progress-json]\n");
            return kCliExitSuccess;
        }
        return run_pull(std::vector<std::string>(argv, argv + argc));
    }
    catch (const std::exception& error) {
        return print_cli_exception("pull", error);
    }
}
