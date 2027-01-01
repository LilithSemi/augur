const std = @import("std");
const Conversation = @import("Conversation.zig");
const template_nemo = @import("template_nemo.zig");
const Tekken = @import("augur-tokenizer").Tekken;

const Message = Conversation.Message;

pub const fixtures = [_]struct { name: []const u8, text: []const u8, ids: []const u8 }{
    .{ .name = "one_user", .text = @embedFile("testdata/nemo_tmpl_one_user.txt"), .ids = @embedFile("testdata/nemo_tmpl_one_user_ids.txt") },
    .{ .name = "system_user", .text = @embedFile("testdata/nemo_tmpl_system_user.txt"), .ids = @embedFile("testdata/nemo_tmpl_system_user_ids.txt") },
    .{ .name = "effort_low", .text = @embedFile("testdata/nemo_tmpl_effort_low.txt"), .ids = @embedFile("testdata/nemo_tmpl_effort_low_ids.txt") },
    .{ .name = "effort_max", .text = @embedFile("testdata/nemo_tmpl_effort_max.txt"), .ids = @embedFile("testdata/nemo_tmpl_effort_max_ids.txt") },
    .{ .name = "multi_turn", .text = @embedFile("testdata/nemo_tmpl_multi_turn.txt"), .ids = @embedFile("testdata/nemo_tmpl_multi_turn_ids.txt") },
    .{ .name = "unicode", .text = @embedFile("testdata/nemo_tmpl_unicode.txt"), .ids = @embedFile("testdata/nemo_tmpl_unicode_ids.txt") },
};

pub const conversations = [_]Conversation{
    .{ .effort = .high, .messages = &.{.{ .role = .user, .content = "Hello, how are you?" }} },
    .{ .effort = .high, .messages = &.{
        .{ .role = .system, .content = "You are helpful." },
        .{ .role = .user, .content = "What is 2+2?" },
    } },
    .{ .effort = .low, .messages = &.{
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "And?" },
    } },
    .{ .effort = .max, .messages = &.{
        .{ .role = .system, .content = "You are helpful." },
        .{ .role = .user, .content = "What is 2+2?" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .system, .content = "S" },
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "And?" },
        .{ .role = .assistant, .content = "Yes." },
        .{ .role = .user, .content = "ok" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .system, .content = "日本語で答えて。" },
        .{ .role = .user, .content = "こんにちは  世界\n" },
    } },
};

test "nemo template every conversation renders to the text mistral-common produced" {
    for (fixtures, conversations) |fixture, conversation| {
        const got = try template_nemo.render(std.testing.allocator, conversation, true);
        defer std.testing.allocator.free(got);
        std.testing.expectEqualStrings(fixture.text, got) catch |err| {
            std.debug.print("fixture {s}\n", .{fixture.name});
            return err;
        };
    }
}
test "nemo template a reasoning field or a tool call on the wrong role is refused" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.Unsupported, template_nemo.render(a, .{
        .messages = &.{.{ .role = .user, .content = "x", .reasoning = "r" }},
    }, true));
    try std.testing.expectError(error.Unsupported, template_nemo.render(a, .{
        .messages = &.{.{ .role = .tool, .content = "x", .tool_calls = &.{.{ .name = "f" }} }},
    }, true));
}

// Cases from mistral-common 1.13.1 with the tekken file of the model, tokenizer version v15.
// `text` is the decoded request and `ids` is what `encode_chat_completion` returned.
const real_cases = [_]struct { name: []const u8, text: []const u8, ids: []const u8 }{
    .{ .name = "tools_one_user", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Weather in Osaka?[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1751,1095,45333,1588,1418,8490,1557,1418,4180,29317,1588,1418,27766,1557,6333,4999,1557,1418,6692,1588,1418,58455,1557,6333,27348,1557,6333,4999,1557,1418,3711,23665,2424,1418,21036,1557,10003,27348,6230,3500,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,54892,1320,159461,1063,4" },
    .{ .name = "tool_round_trip", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Weather in Osaka?[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Osaka\"}</s>[TOOL_RESULTS]{\"temp\": 21}[/TOOL_RESULTS]It is 21 degrees.</s>[INST]Thanks[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1751,1095,45333,1588,1418,8490,1557,1418,4180,29317,1588,1418,27766,1557,6333,4999,1557,1418,6692,1588,1418,58455,1557,6333,27348,1557,6333,4999,1557,1418,3711,23665,2424,1418,21036,1557,10003,27348,6230,3500,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,54892,1320,159461,1063,4,9,1751,1095,45333,32,3745,27348,1557,1418,13508,9978,23665,2,7,3745,10338,1557,1032,2466,1125,8,8088,1460,1032,2466,33693,1046,2,3,30839,4" },
    .{ .name = "two_calls", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Both please[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Osaka\"}[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Kyoto\", \"days\": 2}</s>[TOOL_RESULTS]21[/TOOL_RESULTS][TOOL_RESULTS]19[/TOOL_RESULTS]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1751,1095,45333,1588,1418,8490,1557,1418,4180,29317,1588,1418,27766,1557,6333,4999,1557,1418,6692,1588,1418,58455,1557,6333,27348,1557,6333,4999,1557,1418,3711,23665,2424,1418,21036,1557,10003,27348,6230,3500,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,82212,14111,4,9,1751,1095,45333,32,3745,27348,1557,1418,13508,9978,23665,9,1751,1095,45333,32,3745,27348,1557,1418,101055,4155,1588,1418,48897,1557,1032,1050,1125,2,7,2466,8,7,2130,8" },
    .{ .name = "reasoning_content", .text = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]Greet back.[/THINK]Hello!</s>[INST]And?[/INST]", .ids = "1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,25415,4,34,1071,11385,4320,1046,35,21424,1033,2,3,6890,1063,4" },
    .{ .name = "effort_low_tools", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1751,1095,45333,1588,1418,8490,1557,1418,4180,29317,1588,1418,27766,1557,6333,4999,1557,1418,6692,1588,1418,58455,1557,6333,27348,1557,6333,4999,1557,1418,3711,23665,2424,1418,21036,1557,10003,27348,6230,3500,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,25415,4" },
    .{ .name = "effort_max_system", .text = "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]", .ids = "1,17,5123,24966,1046,18,36,3745,69242,1322,7435,1719,1449,1557,1418,5332,23665,37,3,25415,4" },
    .{ .name = "system_after_user", .text = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST][SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]b[/INST]", .ids = "1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4,17,1115,18,3,1098,4" },
    .{ .name = "two_system_start", .text = "<s>[SYSTEM_PROMPT]s1[/SYSTEM_PROMPT][SYSTEM_PROMPT]s2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]b[/INST]", .ids = "1,17,1115,1049,18,17,1115,1050,18,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1098,4" },
    .{ .name = "think_and_call", .text = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST][THINK]r[/THINK][TOOL_CALLS]f[ARGS]{\"x\": \"y\"}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]", .ids = "1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4,34,1114,35,9,1102,32,3745,1120,1557,1418,1121,23665,2,7,1755,8" },
    .{ .name = "content_and_call", .text = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]Looking.[TOOL_CALLS]f[ARGS]{\"x\": 1.5, \"y\": [1, 2], \"z\": null, \"w\": true}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]", .ids = "1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4,83540,1046,9,1102,32,3745,1120,1557,1032,1049,1046,1053,1044,1418,1121,1557,1638,1049,1044,1032,1050,3681,1418,1122,1557,3165,1044,1418,1119,1557,2879,1125,2,7,1755,8" },
    .{ .name = "no_user", .text = "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT]", .ids = "1,17,1115,18" },
    .{ .name = "tool_unicode", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"日本\\n\\\"q\\\"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1102,1588,1418,8490,1557,1418,36919,2246,1893,1113,1893,1588,1418,27766,1557,6333,4999,1557,1418,6692,1588,1418,58455,1557,1426,3500,3500,1093,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4" },
    .{ .name = "tool_no_description", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1102,1588,1418,8490,1557,29130,1418,27766,1557,1426,3500,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4" },
    .{ .name = "two_tools", .text = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {}}}, {\"type\": \"function\", \"function\": {\"name\": \"g\", \"description\": \"d\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]", .ids = "1,5,1091,3745,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1102,1588,1418,8490,1557,29130,1418,27766,1557,1426,3500,2424,6333,4999,1557,1418,3980,1588,1418,3980,1557,6333,2061,1557,1418,1103,1588,1418,8490,1557,1418,1100,1588,1418,27766,1557,6333,4999,1557,1418,6692,62551,11686,6,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,1097,4" },
};

const weather: Conversation.Tool = .{
    .name = "get_weather",
    .description = "Get weather",
    .parameters = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}",
};

const real_conversations = [_]Conversation{
    .{ .effort = .high, .tools = &.{weather}, .messages = &.{.{ .role = .user, .content = "Weather in Osaka?" }} },
    .{ .effort = .high, .tools = &.{weather}, .messages = &.{
        .{ .role = .user, .content = "Weather in Osaka?" },
        .{ .role = .assistant, .tool_calls = &.{.{ .name = "get_weather", .arguments = &.{.{ .key = "city", .value = "Osaka" }} }} },
        .{ .role = .tool, .content = "{\"temp\": 21}" },
        .{ .role = .assistant, .content = "It is 21 degrees." },
        .{ .role = .user, .content = "Thanks" },
    } },
    .{ .effort = .high, .tools = &.{weather}, .messages = &.{
        .{ .role = .user, .content = "Both please" },
        .{ .role = .assistant, .tool_calls = &.{
            .{ .name = "get_weather", .arguments = &.{.{ .key = "city", .value = "Osaka" }} },
            .{ .name = "get_weather", .arguments = &.{ .{ .key = "city", .value = "Kyoto" }, .{ .key = "days", .value = "2" } } },
        } },
        .{ .role = .tool, .content = "21" },
        .{ .role = .tool, .content = "19" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .reasoning = "Greet back.", .content = "Hello!" },
        .{ .role = .user, .content = "And?" },
    } },
    .{ .effort = .low, .tools = &.{weather}, .messages = &.{.{ .role = .user, .content = "Hi" }} },
    .{ .effort = .max, .messages = &.{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "Hi" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .user, .content = "a" },
        .{ .role = .system, .content = "s" },
        .{ .role = .user, .content = "b" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .system, .content = "s1" },
        .{ .role = .system, .content = "s2" },
        .{ .role = .user, .content = "b" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .user, .content = "a" },
        .{ .role = .assistant, .reasoning = "r", .tool_calls = &.{.{ .name = "f", .arguments = &.{.{ .key = "x", .value = "y" }} }} },
        .{ .role = .tool, .content = "ok" },
    } },
    .{ .effort = .high, .messages = &.{
        .{ .role = .user, .content = "a" },
        .{ .role = .assistant, .content = "Looking.", .tool_calls = &.{.{ .name = "f", .arguments = &.{
            .{ .key = "x", .value = "1.5" },
            .{ .key = "y", .value = "[1,2]" },
            .{ .key = "z", .value = "null" },
            .{ .key = "w", .value = "true" },
        } }} },
        .{ .role = .tool, .content = "ok" },
    } },
    .{ .effort = .high, .messages = &.{.{ .role = .system, .content = "s" }} },
    .{ .effort = .high, .messages = &.{.{ .role = .user, .content = "a" }}, .tools = &.{.{
        .name = "f",
        .description = "日本\n\"q\"",
        .parameters = "{\"type\":\"object\",\"properties\":{}}",
    }} },
    .{ .effort = .high, .messages = &.{.{ .role = .user, .content = "a" }}, .tools = &.{.{ .name = "f", .parameters = "{}" }} },
    .{ .effort = .high, .messages = &.{.{ .role = .user, .content = "a" }}, .tools = &.{
        .{ .name = "f", .parameters = "{}" },
        .{ .name = "g", .description = "d", .parameters = "{\"type\":\"object\"}" },
    } },
};

test "nemo template tools, calls and reasoning render to the text mistral-common produced" {
    for (real_cases, real_conversations) |case, conversation| {
        const got = try template_nemo.render(std.testing.allocator, conversation, true);
        defer std.testing.allocator.free(got);
        std.testing.expectEqualStrings(case.text, got) catch |err| {
            std.debug.print("case {s}\n", .{case.name});
            return err;
        };
    }
}

test "nemo template a system message after a reply is refused as mistral-common refuses it" {
    try std.testing.expectError(error.Unsupported, template_nemo.render(std.testing.allocator, .{ .messages = &.{
        .{ .role = .user, .content = "a" },
        .{ .role = .assistant, .content = "b" },
        .{ .role = .system, .content = "s" },
        .{ .role = .user, .content = "c" },
    } }, true));
}

// Ranks of a cut of the real tekken vocabulary, each at its real rank. The expected ids come
// from mistral-common 1.13.1 reading the same vocabulary.
const named_specials = [_]struct { u32, []const u8 }{
    .{ 0, "<unk>" },
    .{ 1, "<s>" },
    .{ 2, "</s>" },
    .{ 3, "[INST]" },
    .{ 4, "[/INST]" },
    .{ 5, "[AVAILABLE_TOOLS]" },
    .{ 6, "[/AVAILABLE_TOOLS]" },
    .{ 7, "[TOOL_RESULTS]" },
    .{ 8, "[/TOOL_RESULTS]" },
    .{ 9, "[TOOL_CALLS]" },
    .{ 10, "[IMG]" },
    .{ 11, "<pad>" },
    .{ 12, "[IMG_BREAK]" },
    .{ 13, "[IMG_END]" },
    .{ 14, "[PREFIX]" },
    .{ 15, "[MIDDLE]" },
    .{ 16, "[SUFFIX]" },
    .{ 17, "[SYSTEM_PROMPT]" },
    .{ 18, "[/SYSTEM_PROMPT]" },
    .{ 19, "[TOOL_CONTENT]" },
    .{ 24, "[AUDIO]" },
    .{ 25, "[BEGIN_AUDIO]" },
    .{ 32, "[ARGS]" },
    .{ 33, "[CALL_ID]" },
    .{ 34, "[THINK]" },
    .{ 35, "[/THINK]" },
    .{ 36, "[MODEL_SETTINGS]" },
    .{ 37, "[/MODEL_SETTINGS]" },
};

const ranks = [_]struct { u32, []const u8 }{
    .{ 260, "in" },
    .{ 262, "on" },
    .{ 263, " a" },
    .{ 264, "es" },
    .{ 268, "at" },
    .{ 270, "or" },
    .{ 280, "re" },
    .{ 281, "is" },
    .{ 290, "as" },
    .{ 314, "el" },
    .{ 322, "ing" },
    .{ 342, " h" },
    .{ 343, "\xe3\x80" },
    .{ 355, "ig" },
    .{ 362, "\xe3\x80\x82" },
    .{ 364, "ul" },
    .{ 418, " \x22" },
    .{ 431, " y" },
    .{ 449, "ort" },
    .{ 460, " is" },
    .{ 471, "lo" },
    .{ 529, "ow" },
    .{ 557, "\x22:" },
    .{ 579, "ou" },
    .{ 667, "ma" },
    .{ 706, "\xe3\x81" },
    .{ 719, "ff" },
    .{ 755, "ok" },
    .{ 907, " are" },
    .{ 1012, "nd" },
    .{ 1072, " you" },
    .{ 1358, "low" },
    .{ 2182, "igh" },
    .{ 2745, "{\x22" },
    .{ 3030, "hat" },
    .{ 3063, "ful" },
    .{ 3087, " how" },
    .{ 3142, " hel" },
    .{ 4033, "\xe7\xad" },
    .{ 4332, "max" },
    .{ 4485, " help" },
    .{ 4868, "ason" },
    .{ 5890, "And" },
    .{ 6399, "ello" },
    .{ 6435, "_e" },
    .{ 7285, "\xe3\x81\xa7" },
    .{ 7683, "You" },
    .{ 13235, "\xe7\xad\x94" },
    .{ 13603, "What" },
    .{ 20424, "Hello" },
    .{ 22665, "\x22}" },
    .{ 24415, "Hi" },
    .{ 25875, "Yes" },
    .{ 29469, " helpful" },
    .{ 33037, "high" },
    .{ 68242, "reason" },
};

// Tokens the tool and reasoning cases need on top of `ranks`. They stay apart because more
// merges would change how the older fixtures split their non ASCII text.
const more_ranks = [_]struct { u32, []const u8 }{
    .{ 258, "er" },
    .{ 261, " d" },
    .{ 265, " t" },
    .{ 271, "an" },
    .{ 275, "ar" },
    .{ 276, " p" },
    .{ 285, "it" },
    .{ 288, "le" },
    .{ 291, " de" },
    .{ 299, "ro" },
    .{ 307, "ion" },
    .{ 308, " b" },
    .{ 309, " n" },
    .{ 310, "un" },
    .{ 312, "et" },
    .{ 320, " in" },
    .{ 323, "am" },
    .{ 326, " w" },
    .{ 335, "ct" },
    .{ 340, "qu" },
    .{ 348, "te" },
    .{ 386, "ie" },
    .{ 396, "ot" },
    .{ 406, "ac" },
    .{ 426, " {" },
    .{ 443, "tr" },
    .{ 475, "ri" },
    .{ 485, "pe" },
    .{ 516, "ath" },
    .{ 525, "ue" },
    .{ 534, "ame" },
    .{ 551, "ak" },
    .{ 584, "ction" },
    .{ 588, "\x22," },
    .{ 594, " O" },
    .{ 638, " [" },
    .{ 648, " tr" },
    .{ 649, "pt" },
    .{ 691, "per" },
    .{ 696, "ity" },
    .{ 705, "ect" },
    .{ 751, "get" },
    .{ 766, "ire" },
    .{ 780, "ies" },
    .{ 793, " we" },
    .{ 804, "tem" },
    .{ 826, "ack" },
    .{ 828, "ase" },
    .{ 849, "ys" },
    .{ 886, "ype" },
    .{ 893, "\x5c\x22" },
    .{ 916, "tring" },
    .{ 920, "par" },
    .{ 957, "ject" },
    .{ 965, "pro" },
    .{ 974, "ob" },
    .{ 1014, "we" },
    .{ 1050, "ks" },
    .{ 1059, "\xe6\x9c" },
    .{ 1061, "name" },
    .{ 1102, "ull" },
    .{ 1126, "unction" },
    .{ 1130, "19" },
    .{ 1172, "cri" },
    .{ 1191, "ption" },
    .{ 1246, "\x5cn" },
    .{ 1289, "da" },
    .{ 1380, "\xe6\x97" },
    .{ 1424, "}," },
    .{ 1466, "21" },
    .{ 1588, "ree" },
    .{ 1602, "eter" },
    .{ 1621, "param" },
    .{ 1879, " true" },
    .{ 2057, "pert" },
    .{ 2112, "quire" },
    .{ 2135, "Th" },
    .{ 2165, " null" },
    .{ 2294, "oth" },
    .{ 2500, "}}" },
    .{ 2521, "cription" },
    .{ 2525, "\xe6\x97\xa5" },
    .{ 2681, "]," },
    .{ 2702, " br" },
    .{ 2711, "string" },
    .{ 2792, "ather" },
    .{ 2869, "parameter" },
    .{ 2980, "function" },
    .{ 3155, "oto" },
    .{ 3180, "Get" },
    .{ 3320, " back" },
    .{ 3359, "We" },
    .{ 3913, "des" },
    .{ 3999, "type" },
    .{ 4023, "lease" },
    .{ 4050, "ief" },
    .{ 4123, "Be" },
    .{ 4429, "Lo" },
    .{ 4804, " deg" },
    .{ 5230, "\x22]" },
    .{ 5333, " {\x22" },
    .{ 5692, "object" },
    .{ 5871, "\xe6\x9c\xac" },
    .{ 5970, "perties" },
    .{ 6375, "anks" },
    .{ 7088, "It" },
    .{ 7490, "description" },
    .{ 7924, " Os" },
    .{ 8547, "quired" },
    .{ 8978, "aka" },
    .{ 9003, " [\x22" },
    .{ 9338, "temp" },
    .{ 10385, "reet" },
    .{ 10686, "}]" },
    .{ 11527, "oking" },
    .{ 12508, "Os" },
    .{ 13111, " please" },
    .{ 16336, " degree" },
    .{ 20036, "required" },
    .{ 23966, " brief" },
    .{ 26348, "city" },
    .{ 26766, "parameters" },
    .{ 28130, " \x22\x22," },
    .{ 28317, " weather" },
    .{ 29839, "Thanks" },
    .{ 32693, " degrees" },
    .{ 35919, "\xe6\x97\xa5\xe6\x9c\xac" },
    .{ 44333, "weather" },
    .{ 47897, "days" },
    .{ 53892, "Weather" },
    .{ 57455, "properties" },
    .{ 61551, "\x22}}" },
    .{ 81212, "Both" },
    .{ 82540, "Looking" },
    .{ 100055, "Ky" },
    .{ 158461, " Osaka" },
};

const special_count = 1000;

const pattern =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

/// Builds the vocabulary file. A rank with no entry in `ranks` gets a filler token that no
/// text can produce.
pub fn miniJson(allocator: std.mem.Allocator) ![]u8 {
    return jsonOf(allocator, &ranks);
}

/// The vocabulary of `miniJson` with the ranks of `more_ranks` added.
pub fn fullJson(allocator: std.mem.Allocator) ![]u8 {
    var all: std.ArrayList(Entry) = .empty;
    defer all.deinit(allocator);
    try all.appendSlice(allocator, &ranks);
    try all.appendSlice(allocator, &more_ranks);
    std.mem.sort(Entry, all.items, {}, struct {
        fn less(_: void, a: Entry, b: Entry) bool {
            return a[0] < b[0];
        }
    }.less);
    return jsonOf(allocator, all.items);
}

const Entry = struct { u32, []const u8 };

fn jsonOf(allocator: std.mem.Allocator, list: []const Entry) ![]u8 {
    const top_rank = list[list.len - 1][0];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"config\":{\"pattern\":\"");
    for (pattern) |c| {
        if (c == '\\' or c == '"') try out.append(allocator, '\\');
        try out.append(allocator, c);
    }
    try out.print(allocator, "\",\"default_num_special_tokens\":{d}}},\"vocab\":[", .{special_count});

    var next: usize = 0;
    var rank: u32 = 0;
    while (rank <= top_rank) : (rank += 1) {
        var one: [1]u8 = undefined;
        var filler: [4]u8 = .{ 0xff, @intCast(rank >> 16), @intCast((rank >> 8) & 0xff), @intCast(rank & 0xff) };
        var token: []const u8 = &filler;
        if (rank < 256) {
            one[0] = @intCast(rank);
            token = &one;
        } else if (list[next][0] == rank) {
            token = list[next][1];
            next += 1;
        }
        var enc: [128]u8 = undefined;
        const text = std.base64.standard.Encoder.encode(&enc, token);
        if (rank > 0) try out.append(allocator, ',');
        try out.print(allocator, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ rank, text });
    }

    try out.appendSlice(allocator, "],\"special_tokens\":[");
    var id: u32 = 0;
    while (id < special_count) : (id += 1) {
        if (id > 0) try out.append(allocator, ',');
        var name: ?[]const u8 = null;
        for (named_specials) |entry| {
            if (entry[0] == id) name = entry[1];
        }
        if (name) |n| {
            try out.print(allocator, "{{\"rank\":{d},\"token_str\":\"{s}\"}}", .{ id, n });
        } else {
            try out.print(allocator, "{{\"rank\":{d},\"token_str\":\"<SPECIAL_{d}>\"}}", .{ id, id });
        }
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

test "nemo template the rendered text encodes to the ids mistral-common produced" {
    const a = std.testing.allocator;
    const json = try miniJson(a);
    defer a.free(json);
    var tk = try Tekken.init(a, json);
    defer tk.deinit();

    for (fixtures, conversations) |fixture, conversation| {
        const text = try template_nemo.render(a, conversation, true);
        defer a.free(text);
        const got = try tk.encode(a, text, .{ .parse_specials = true });
        defer a.free(got);

        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        var fields = std.mem.tokenizeScalar(u8, std.mem.trim(u8, fixture.ids, " \r\n"), ',');
        while (fields.next()) |f| try want.append(a, try std.fmt.parseInt(u32, f, 10));
        std.testing.expectEqualSlices(u32, want.items, got) catch |err| {
            std.debug.print("fixture {s}\n", .{fixture.name});
            return err;
        };
    }

    const hello = try tk.encode(a, fixtures[0].text, .{ .parse_specials = true });
    defer a.free(hello);
    try std.testing.expectEqualSlices(u32, &.{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 1044, 4087, 1907, 2072, 1063, 4 }, hello);
    const sys = try tk.encode(a, fixtures[1].text, .{ .parse_specials = true });
    defer a.free(sys);
    try std.testing.expectEqualSlices(u32, &.{ 1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4 }, sys);
    // A different effort changes the ids, so a stale list cannot pass.
    const max = try tk.encode(a, fixtures[3].text, .{ .parse_specials = true });
    defer a.free(max);
    try std.testing.expect(!std.mem.eql(u32, sys, max));
}

test "nemo template tool and reasoning conversations encode to the ids mistral-common produced" {
    const a = std.testing.allocator;
    const json = try fullJson(a);
    defer a.free(json);
    var tk = try Tekken.init(a, json);
    defer tk.deinit();

    for (real_cases, real_conversations) |case, conversation| {
        const text = try template_nemo.render(a, conversation, true);
        defer a.free(text);
        const got = try tk.encode(a, text, .{ .parse_specials = true });
        defer a.free(got);

        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        var fields = std.mem.tokenizeScalar(u8, case.ids, ',');
        while (fields.next()) |f| try want.append(a, try std.fmt.parseInt(u32, f, 10));
        std.testing.expectEqualSlices(u32, want.items, got) catch |err| {
            std.debug.print("case {s}\n", .{case.name});
            return err;
        };
    }
}
