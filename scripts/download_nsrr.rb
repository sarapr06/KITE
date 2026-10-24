#!/usr/bin/env ruby
# frozen_string_literal: true

# Sequential NSRR downloads. Token is read from a gitignored file, never argv.
# Usage: ruby scripts/download_nsrr.rb

$stdout.sync = true
$stderr.sync = true

require "fileutils"
require "nsrr/models/dataset"

ROOT = "/Volumes/MAK Drive/kite"
TOKEN_FILE = File.join(ROOT, ".nsrr_token")
DEST = File.join(ROOT, "data", "nsrr")
DATASETS = %w[abc apples cfs homepap mesa naps wsc].freeze

abort("Missing #{TOKEN_FILE}") unless File.file?(TOKEN_FILE)
token = File.read(TOKEN_FILE).gsub(/\s+/, "")
abort("Token file is empty") if token.empty?

FileUtils.mkdir_p(DEST)
Dir.chdir(DEST)

puts "Nsrr dest=#{DEST}"
DATASETS.each do |slug|
  puts "\n#{'=' * 72}"
  puts "=== #{Time.now}  #{slug}"
  puts "=" * 72
  dataset = Nsrr::Models::Dataset.find(slug, token)
  unless dataset
    warn "Dataset #{slug} not found or unauthorized — skipping"
    next
  end
  dataset.download(nil, method: "fast", depth: "recursive", file: /.*/)
  puts "=== done #{slug} ==="
end

puts "\nNSRR DOWNLOADS DONE #{Time.now}"
