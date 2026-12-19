-- Angie v1 bridge. Load through Tools > Scripting while a GBA game is running.
-- ASCII line protocol on 127.0.0.1:8765; one client at a time.
-- PING | STATUS | CAPTURE | PRESS <button> <1..12> | WAIT <1..12> | RELEASE
-- Replies: OK <value> or ERR <reason>. PRESS/WAIT reply after frames elapse.
local HOST, PORT = "127.0.0.1", 8765
local CAPTURE = assert(ANGIE_ROOT, "Set ANGIE_ROOT to the project folder first") .. "/agent/data/captures/current.png"
local KEYS = {A=0, B=1, SELECT=2, START=3, RIGHT=4,
              LEFT=5, UP=6, DOWN=7, R=8, L=9}
local server, client, pending, input_buffer = nil, nil, nil, ""
local active_key = nil

local function release()
    if active_key then
        emu:clearKey(active_key)
        active_key = nil
    end
end

local function disconnect()
    release()
    pending = nil
    input_buffer = ""
    if client then client:close(); client = nil end
end

local function reply(line)
    if not client then return end
    local sent, err = client:send(line .. "\n")
    if not sent then
        console:error("Angie send failed: " .. tostring(err))
        disconnect()
    end
end

local function handle(line)
    if pending then reply("ERR busy"); return end
    if line == "PING" then reply("OK PONG"); return end
    if line == "STATUS" then reply("OK " .. tostring(emu:currentFrame())); return end
    if line == "RELEASE" then release(); reply("OK released"); return end
    if line == "CAPTURE" then
        local ok, result = pcall(function() return emu:screenshot(CAPTURE) end)
        if ok and result ~= false then reply("OK " .. CAPTURE)
        else reply("ERR capture_failed") end
        return
    end
    local cmd, button, count = line:match("^(PRESS) ([A-Z]+) (%d+)$")
    if not cmd then
        cmd, count = line:match("^(WAIT) (%d+)$")
    end
    if not cmd then reply("ERR bad_command"); return end
    count = tonumber(count)
    if not count or count < 1 or count > 12 then reply("ERR bad_frames"); return end
    if cmd == "PRESS" then
        if not KEYS[button] then reply("ERR bad_button"); return end
        active_key = KEYS[button]
        emu:addKey(active_key)
    end
    pending = {remaining=count}
end

local function received()
    if not client then return end
    while true do
        local chunk, err = client:receive(1024)
        if not chunk then
            if err ~= socket.ERRORS.AGAIN then disconnect() end
            return
        end
        input_buffer = input_buffer .. chunk
        if #input_buffer > 4096 then reply("ERR line_too_long"); disconnect(); return end
        while true do
            local pos = input_buffer:find("\n", 1, true)
            if not pos then break end
            local line = input_buffer:sub(1, pos - 1):gsub("\r$", "")
            input_buffer = input_buffer:sub(pos + 1)
            handle(line)
        end
    end
end

local function accepted()
    local sock, err = server:accept()
    if not sock then console:error("Angie accept: " .. tostring(err)); return end
    if client then sock:send("ERR busy\n"); sock:close(); return end
    client = sock
    input_buffer = ""
    client:add("received", received)
    client:add("error", disconnect)
    console:log("Angie connected")
end

local function tick()
    if not pending then return end
    pending.remaining = pending.remaining - 1
    if pending.remaining <= 0 then
        release()
        pending = nil
        reply("OK " .. tostring(emu:currentFrame()))
    end
end

server = assert(socket.bind(HOST, PORT))
assert(server:listen(1))
server:add("received", accepted)
callbacks:add("frame", tick)
callbacks:add("stop", function() disconnect(); if server then server:close(); server=nil end end)
callbacks:add("crashed", disconnect)
console:log("Angie bridge listening on " .. HOST .. ":" .. PORT)
