// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// One request-error mapping for the HTTP API, matching gRPC and the CLI: audio::AudioError -> its
// own status (422 for audio that cannot be decoded, 400 otherwise), std::invalid_argument -> 400,
// asr::ResourceExhausted -> 429, asr::Unavailable -> 503, asr::Cancelled -> 499 (the client is
// gone), anything else -> 500.
// The HTTP upload routes answer audio over --max-audio-seconds with 413 audio_too_long instead
// (audio_too_long below), and a body over --max-upload-mb with 413 request_too_large.
#pragma once

#include <cstddef>
#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include "audio_ingest.h"  // audio::AudioError

#if defined(NEMO_SPEECH_REGISTRY_ASR)
#include "errors.h"  // asr::ResourceExhausted, asr::Unavailable, asr::Cancelled
#endif

namespace nemo_speech::http {

struct RequestError {
    int status = 500;
    std::string type = "server_error";    // OpenAI error.type
    std::string code = "internal_error";  // realtime error.code: the gRPC status name, lower case
    std::string message = "unknown server error";
};

inline RequestError
request_error(const std::exception_ptr& error) {
    try {
        if (error)
            std::rethrow_exception(error);
    }
    catch (const audio::AudioError& e) {  // before invalid_argument, which it derives from
        return {e.http_status(), "invalid_request_error", "invalid_argument", e.what()};
    }
    catch (const std::invalid_argument& e) {
        return {400, "invalid_request_error", "invalid_argument", e.what()};
    }
#if defined(NEMO_SPEECH_REGISTRY_ASR)
    catch (const asr::ResourceExhausted& e) {
        return {429, "rate_limit_error", "resource_exhausted", e.what()};
    }
    catch (const asr::Unavailable& e) {
        return {503, "server_error", "unavailable", e.what()};
    }
    catch (const asr::Cancelled& e) {
        return {499, "client_closed_request", "cancelled", e.what()};
    }
#endif
    catch (const std::exception& e) {
        return {500, "server_error", "internal_error", e.what()};
    }
    catch (...) {
    }
    return {};
}

// An upload longer than the server's --max-audio-seconds: 413, error.type "audio_too_long", with
// both durations so a client can split the audio. audio_seconds is the upload's length (or, when
// the decoder could not tell it, the limit). nullopt for any other error.
struct AudioTooLong {
    int status = 413;
    std::string type = "audio_too_long";
    std::string message;
    int max_audio_seconds = 0;
    double audio_seconds = 0.0;
};

inline std::optional<AudioTooLong>
audio_too_long(const std::exception_ptr& error, int max_audio_seconds) {
    try {
        if (error)
            std::rethrow_exception(error);
    }
    catch (const audio::AudioLimitError& e) {
        AudioTooLong out;
        out.max_audio_seconds = max_audio_seconds;
        char buf[160];
        if (const auto seconds = e.audio_seconds()) {
            out.audio_seconds = *seconds;
            std::snprintf(
                buf, sizeof(buf),
                "audio is %.1f s long; this server accepts at most %d s per upload", *seconds,
                max_audio_seconds);
        } else {
            out.audio_seconds = max_audio_seconds;
            std::snprintf(
                buf, sizeof(buf), "audio is longer than this server's limit of %d s per upload",
                max_audio_seconds);
        }
        out.message = buf;
        return out;
    }
    catch (...) {
    }
    return std::nullopt;
}

// A request body over --max-upload-mb: 413, error.type "request_too_large".
inline std::string
request_too_large_message(size_t max_request_bytes) {
    char buf[160];
    std::snprintf(
        buf, sizeof(buf), "request body exceeds this server's limit of %zu bytes (%zu MiB)",
        max_request_bytes, max_request_bytes / (1024 * 1024));
    return buf;
}

}  // namespace nemo_speech::http
