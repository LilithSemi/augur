const std = @import("std");
const Conversation = @import("Conversation.zig");
const template_qwen = @import("template_qwen.zig");

const testing = std.testing;

const Case = struct { name: []const u8, conversation: Conversation, text: []const u8 };

// Rendered by jinja2 from `chat_template.jinja` of the model. `reasoning_effort` was xhigh for
// max, medium for high and low for low.
const cases = [_]Case{
    .{
        .name = "user_default",
        .conversation = .{ .messages = &.{
            .{ .role = .user, .content = "What is 2+2?" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "system_high",
        .conversation = .{ .effort = .high, .messages = &.{
            .{ .role = .system, .content = "You are terse." },
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "system_low",
        .conversation = .{ .effort = .low, .messages = &.{
            .{ .role = .system, .content = "You are terse." },
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "system_max",
        .conversation = .{ .effort = .max, .messages = &.{
            .{ .role = .system, .content = "You are terse." },
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "off_system",
        .conversation = .{ .thinking = false, .messages = &.{
            .{ .role = .system, .content = "You are a helpful assistant." },
            .{ .role = .user, .content = "Why is the sky blue?" },
        } },
        .text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    .{
        .name = "off_plain",
        .conversation = .{ .effort = .low, .thinking = false, .messages = &.{
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    .{
        .name = "blank_system_low",
        .conversation = .{ .effort = .low, .messages = &.{
            .{ .role = .system, .content = " \n " },
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "blank_system_high",
        .conversation = .{ .effort = .high, .messages = &.{
            .{ .role = .system, .content = "  " },
            .{ .role = .user, .content = "Hi" },
        } },
        .text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "trimmed",
        .conversation = .{ .effort = .high, .messages = &.{
            .{ .role = .system, .content = "\n  Rules.  \n" },
            .{ .role = .user, .content = "\n Padded question \n\n" },
        } },
        .text = "<|im_start|>system\nRules.<|im_end|>\n<|im_start|>user\nPadded question<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "history",
        .conversation = .{ .effort = .high, .messages = &.{
            .{ .role = .user, .content = "Hello" },
            .{ .role = .assistant, .content = "Hi there.", .reasoning = "Short greeting." },
            .{ .role = .user, .content = "And now?" },
            .{ .role = .assistant, .content = "Fine.\n" },
            .{ .role = .user, .content = "ok" },
        } },
        .text = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\nShort greeting.\n</think>\n\nHi there.<|im_end|>\n<|im_start|>user\nAnd now?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nFine.<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "history_off",
        .conversation = .{ .thinking = false, .messages = &.{
            .{ .role = .user, .content = "Hello" },
            .{ .role = .assistant, .content = "Hi there." },
            .{ .role = .user, .content = "And now?" },
        } },
        .text = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi there.<|im_end|>\n<|im_start|>user\nAnd now?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    .{
        .name = "tools_one",
        .conversation = .{ .tools = &.{.{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }}, .messages = &.{
            .{ .role = .user, .content = "Weather in Osaka?" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nWeather in Osaka?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "tools_system_two",
        .conversation = .{ .effort = .low, .tools = &.{ .{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }, .{ .name = "search", .description = "Suche: \u{65e5}\u{672c} \"q\"", .parameters = "{\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}" }, .{ .name = "bare" } }, .messages = &.{
            .{ .role = .system, .content = "Be brief." },
            .{ .role = .user, .content = "Search or weather?" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"search\", \"description\": \"Suche: \u{65e5}\u{672c} \\\"q\\\"\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}}}\n{\"type\": \"function\", \"function\": {\"name\": \"bare\"}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nSearch or weather?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "tools_off",
        .conversation = .{ .thinking = false, .tools = &.{.{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }}, .messages = &.{
            .{ .role = .user, .content = "Weather?" },
        } },
        .text = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    .{
        .name = "tool_round_trip",
        .conversation = .{ .effort = .high, .tools = &.{.{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }}, .messages = &.{
            .{ .role = .user, .content = "Weather in Osaka?" },
            .{ .role = .assistant, .content = "Let me look.", .reasoning = "Need a lookup.", .tool_calls = &.{.{ .name = "get_weather", .arguments = &.{ .{ .key = "city", .value = "Osaka" }, .{ .key = "days", .value = "3" }, .{ .key = "opts", .value = "{\"a\":[1,2],\"b\":null}" } } }} },
            .{ .role = .tool, .content = "{\"temp\": 21}" },
            .{ .role = .assistant, .content = "It is 21 degrees." },
            .{ .role = .user, .content = "Thanks" },
        } },
        .text = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nWeather in Osaka?<|im_end|>\n<|im_start|>assistant\n<think>\nNeed a lookup.\n</think>\n\nLet me look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2], \"b\": null}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nIt is 21 degrees.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "call_no_content",
        .conversation = .{ .tools = &.{ .{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }, .{ .name = "search", .description = "Suche: \u{65e5}\u{672c} \"q\"", .parameters = "{\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}" } }, .messages = &.{
            .{ .role = .user, .content = "Go" },
            .{ .role = .assistant, .content = "", .tool_calls = &.{ .{ .name = "get_weather", .arguments = &.{.{ .key = "city", .value = "A" }} }, .{ .name = "search", .arguments = &.{.{ .key = "q", .value = "x y" }} } } },
            .{ .role = .tool, .content = "one" },
            .{ .role = .tool, .content = "two" },
            .{ .role = .user, .content = "Next" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"search\", \"description\": \"Suche: \u{65e5}\u{672c} \\\"q\\\"\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=search>\n<parameter=q>\nx y\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "tool_last",
        .conversation = .{ .effort = .high, .tools = &.{.{ .name = "get_weather", .description = "Look up the weather for a city", .parameters = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}" }}, .messages = &.{
            .{ .role = .user, .content = "Go" },
            .{ .role = .assistant, .content = "", .tool_calls = &.{.{ .name = "get_weather", .arguments = &.{.{ .key = "city", .value = "A" }} }} },
            .{ .role = .tool, .content = "sunny" },
        } },
        .text = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Look up the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
    .{
        .name = "unicode",
        .conversation = .{ .effort = .low, .messages = &.{
            .{ .role = .system, .content = "\u{65e5}\u{672c}\u{8a9e}\u{3067}\u{7b54}\u{3048}\u{3066}\u{3002}" },
            .{ .role = .user, .content = "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}  \u{4e16}\u{754c}\n" },
        } },
        .text = "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\n\u{65e5}\u{672c}\u{8a9e}\u{3067}\u{7b54}\u{3048}\u{3066}\u{3002}<|im_end|>\n<|im_start|>user\n\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}  \u{4e16}\u{754c}<|im_end|>\n<|im_start|>assistant\n<think>\n",
    },
};

test "every conversation renders to the text of the Jinja template" {
    for (cases) |case| {
        const got = try template_qwen.render(testing.allocator, case.conversation, true);
        defer testing.allocator.free(got);
        testing.expectEqualStrings(case.text, got) catch |err| {
            std.debug.print("case {s}\n", .{case.name});
            return err;
        };
    }
}

test "a conversation with no user question or a late system message is refused" {
    const a = testing.allocator;
    try testing.expectError(error.Unsupported, template_qwen.render(a, .{ .messages = &.{} }, true));
    try testing.expectError(error.Unsupported, template_qwen.render(a, .{
        .messages = &.{.{ .role = .assistant, .content = "x" }},
    }, true));
    try testing.expectError(error.Unsupported, template_qwen.render(a, .{
        .messages = &.{ .{ .role = .user, .content = "x" }, .{ .role = .system, .content = "late" } },
    }, true));
}

test "a prompt without the generation prompt stops after the last turn" {
    const got = try template_qwen.render(testing.allocator, .{ .thinking = false, .messages = &.{.{ .role = .user, .content = "Hi" }} }, false);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("<|im_start|>user\nHi<|im_end|>\n", got);
}

// The chats of the recorded greedy runs. Their prompt ids decode to the text that
// these conversations render to, with thinking off. The ids were encoded again by the
// tokenizer of the model and came out equal.
const recorded = [_]struct { name: []const u8, user: []const u8, ids: usize }{
    .{ .name = "code", .user = "Write a Python function that returns the n-th Fibonacci number using iteration, with a docstring and a short example.", .ids = 46 },
    .{ .name = "fact", .user = "What is the capital of Australia, and why was it chosen over Sydney and Melbourne? Answer in a few sentences.", .ids = 46 },
    .{ .name = "json", .user = "Return a JSON object describing the three largest planets in the Solar System. Use the keys \"name\", \"equatorial_radius_km\", \"known_moons\", and \"has_rings\" (boolean) for each planet, inside a top-level array called \"planets\". Output only the JSON, no prose.", .ids = 85 },
    .{ .name = "list", .user = "List ten practical tips for running a productive one-hour team meeting. Number them and keep each tip to a single sentence.", .ids = 47 },
    .{ .name = "math", .user = "A cyclist leaves town at 9:00 am riding at 18 km/h. A second cyclist leaves the same town at 9:40 am riding the same road at 27 km/h. At what time does the second cyclist catch the first, and how far from town are they? Show your reasoning step by step, then give the final answer.", .ids = 99 },
    .{ .name = "multilingual", .user = "\u{8bf7}\u{7528}\u{4e2d}\u{6587}\u{89e3}\u{91ca}\u{4ec0}\u{4e48}\u{662f}\u{5149}\u{5408}\u{4f5c}\u{7528}\u{ff0c}\u{5e76}\u{4e3e}\u{4e00}\u{4e2a}\u{65e5}\u{5e38}\u{751f}\u{6d3b}\u{4e2d}\u{53ef}\u{4ee5}\u{89c2}\u{5bdf}\u{5230}\u{7684}\u{4f8b}\u{5b50}\u{3002}\u{8bf7}\u{63a7}\u{5236}\u{5728}\u{4e94}\u{53e5}\u{8bdd}\u{4ee5}\u{5185}\u{3002}", .ids = 43 },
    .{ .name = "prose", .user = "Write a vivid descriptive passage of about 150 words about a summer rainstorm arriving over a small desert town at dusk. Use concrete sensory detail and avoid cliches.", .ids = 58 },
    .{ .name = "sky", .user = "In one short sentence, explain why the daytime sky usually appears blue.", .ids = 37 },
    .{ .name = "story", .user = "Write the opening paragraph of a short story about a lighthouse keeper who discovers a message in a bottle.", .ids = 44 },
};

test "the recorded prompts render to the text of their ids" {
    for (recorded) |case| {
        const want = try std.mem.concat(testing.allocator, u8, &.{
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
            case.user,
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        });
        defer testing.allocator.free(want);
        const got = try template_qwen.render(testing.allocator, .{
            .thinking = false,
            .messages = &.{
                .{ .role = .system, .content = "You are a helpful assistant." },
                .{ .role = .user, .content = case.user },
            },
        }, true);
        defer testing.allocator.free(got);
        testing.expectEqualStrings(want, got) catch |err| {
            std.debug.print("prompt {s}\n", .{case.name});
            return err;
        };
    }
}
