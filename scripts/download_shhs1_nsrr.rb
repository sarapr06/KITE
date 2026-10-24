#!/usr/bin/env ruby
# frozen_string_literal: true

# Resume-safe SHHS1 EDF + annotation download via the nsrr CLI.
# Token is read from .nsrr_token (gitignored).

$stdout.sync = true
$stderr.sync = true

ROOT = "/Volumes/MAK Drive/kite"
TOKEN_FILE = File.join(ROOT, ".nsrr_token")
DEST = File.join(ROOT, "data", "nsrr")
PATHS = [
  "shhs/polysomnography/edfs/shhs1",
  "shhs/polysomnography/annotations-events-nsrr/shhs1",
].freeze

abort("Missing #{TOKEN_FILE}") unless File.file?(TOKEN_FILE)
token = File.read(TOKEN_FILE).gsub(/\s+/, "")
abort("Token file is empty") if token.empty?

ENV["PATH"] = "/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin:#{ENV["PATH"]}"
Dir.mkdir(DEST) unless File.directory?(DEST)
Dir.chdir(DEST)

PATHS.each do |path|
  puts "\n#{'=' * 72}"
  puts "=== #{Time.now}  #{path}"
  puts "=" * 72
  ok = system("nsrr", "download", path, "--fast", "--token=#{token}")
  abort("nsrr download failed for #{path}") unless ok
  puts "=== done #{path} ==="
end

puts "\nSHHS1 NSRR DOWNLOAD DONE #{Time.now}"
