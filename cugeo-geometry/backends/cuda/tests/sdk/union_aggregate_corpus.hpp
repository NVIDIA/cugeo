// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Captured ST_Union corpus: tests/geometry/fixtures/union-aggregate/cases.json
// (tools/geometry_union_aggregate_oracle.py). The JSON reader admits only its value forms.

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace union_aggregate_corpus {

struct Json {
    enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject } kind = Kind::kNull;
    bool boolean = false;
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::map<std::string, Json> fields;
    const Json& at(const std::string& name) const {
        const auto found = fields.find(name);
        if (kind != Kind::kObject || found == fields.end())
            throw std::runtime_error("corpus field missing: " + name);
        return found->second;
    }
    bool null() const { return kind == Kind::kNull; }
};

class Reader {
  public:
    explicit Reader(std::string text) : text_(std::move(text)) {}
    Json read() {
        Json value = parse();
        space();
        if (at_ != text_.size()) fail("trailing text");
        return value;
    }

  private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("corpus JSON: ") + what + " at byte " +
                                 std::to_string(at_));
    }
    void space() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_]))) ++at_;
    }
    bool take(char c) {
        space();
        if (at_ < text_.size() && text_[at_] == c) {
            ++at_;
            return true;
        }
        return false;
    }
    void word(const char* w) {
        for (const char* p = w; *p; ++p)
            if (at_ >= text_.size() || text_[at_++] != *p) fail("bad literal");
    }
    std::string string() {
        if (!take('"')) fail("expected a string");
        std::string out;
        while (at_ < text_.size() && text_[at_] != '"') {
            char c = text_[at_++];
            if (c == '\\') {
                if (at_ >= text_.size()) fail("truncated escape");
                const char e = text_[at_++];
                if (e == 'n') c = '\n';
                else if (e == 't') c = '\t';
                else if (e == '"' || e == '\\' || e == '/') c = e;
                else if (e == 'u') {
                    if (at_ + 4 > text_.size()) fail("truncated unicode escape");
                    const auto code = std::stoul(text_.substr(at_, 4), nullptr, 16);
                    at_ += 4;
                    if (code > 0x7f) fail("non-ASCII escape");
                    c = char(code);
                } else fail("unknown escape");
            }
            out.push_back(c);
        }
        if (!take('"')) fail("unterminated string");
        return out;
    }
    Json parse() {
        space();
        if (at_ >= text_.size()) fail("unexpected end");
        Json v;
        const char c = text_[at_];
        if (c == '{') {
            ++at_;
            v.kind = Json::Kind::kObject;
            if (take('}')) return v;
            do {
                auto name = string();
                if (!take(':')) fail("expected ':'");
                v.fields[name] = parse();
            } while (take(','));
            if (!take('}')) fail("expected '}'");
        } else if (c == '[') {
            ++at_;
            v.kind = Json::Kind::kArray;
            if (take(']')) return v;
            do v.items.push_back(parse());
            while (take(','));
            if (!take(']')) fail("expected ']'");
        } else if (c == '"') {
            v.kind = Json::Kind::kString;
            v.text = string();
        } else if (c == 't') {
            word("true");
            v.kind = Json::Kind::kBool;
            v.boolean = true;
        } else if (c == 'f') {
            word("false");
            v.kind = Json::Kind::kBool;
        } else if (c == 'n') {
            word("null");
        } else {
            size_t used = 0;
            v.kind = Json::Kind::kNumber;
            v.number = std::stod(text_.substr(at_, 32), &used);
            if (used == 0) fail("bad number");
            at_ += used;
        }
        return v;
    }
    std::string text_;
    size_t at_ = 0;
};

struct Input {
    int64_t id = 0;
    std::optional<int64_t> key;
    std::string wkb;  // ISO WKB hex; empty for NULL
};

struct Group {
    std::optional<int64_t> key;
    std::string ewkb;  // the reference's EWKB hex; empty for NULL
};

struct Case {
    std::string name;
    bool keyed = false;
    int32_t srid = 0;
    std::vector<Input> inputs;  // in id order
    std::vector<Group> groups;  // in key order, NULL first
};

inline std::optional<int64_t> key_of(const Json& value) {
    if (value.null()) return std::nullopt;
    return int64_t(value.number);
}

// Every case with captured rows (a reference error case has none).
inline std::vector<Case> read_cases(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::stringstream text;
    text << file.rdbuf();
    const Json records = Reader(text.str()).read();
    std::vector<Case> cases;
    for (const auto& record : records.items) {
        if (record.at("outcome").text != "rows") continue;
        const auto& spec = record.at("spec");
        Case c;
        c.name = spec.at("name").text;
        c.keyed = spec.at("keyed").boolean;
        c.srid = int32_t(spec.at("srid").number);
        for (const auto& row : spec.at("inputs").items)
            c.inputs.push_back({int64_t(row.at("id").number), key_of(row.at("key")),
                                row.at("wkb").null() ? std::string() : row.at("wkb").text});
        for (const auto& row : record.at("rows").items) {
            const auto& geometry = row.at("geometry");
            c.groups.push_back({key_of(row.at("key")),
                                geometry.at("ewkb").null() ? std::string()
                                                           : geometry.at("ewkb").text});
        }
        cases.push_back(std::move(c));
    }
    if (cases.empty()) throw std::runtime_error("corpus holds no case");
    return cases;
}

// The ISO WKB hex of little-endian EWKB hex: the root's SRID flag and word
// removed (members carry none).
inline std::string iso_of(const std::string& ewkb) {
    if (ewkb.size() < 18 || ewkb.substr(0, 2) != "01") throw std::runtime_error("EWKB header");
    const auto type = std::stoul(ewkb.substr(2, 8), nullptr, 16);
    // The type word is little-endian: bytes 2..9 of the hex, SRID flag 0x20
    // in its last byte.
    const auto flags = (type & 0xffu);
    if (!(flags & 0x20u)) return ewkb;
    std::string out = ewkb.substr(0, 8);
    char high[3];
    std::snprintf(high, sizeof(high), "%02x", unsigned(flags & ~0x20u));
    out += high;
    out += ewkb.substr(18);
    return out;
}

}  // namespace union_aggregate_corpus
