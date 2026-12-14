// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "media/dji_timed_metadata.hpp"
#include "media/gpmf_metadata.hpp"
#include "media/media_probe.hpp"
#include "media/metadata_observation.hpp"
#include "media/source_exif.hpp"
#include "media/source_metadata.hpp"
#include "media/srt_metadata.hpp"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <ostream>
#include <sstream>
#include <type_traits>
#include <vector>
namespace lfs::media::json_detail {
    using nlohmann::json;
    inline std::string dump(const json& value) {
        // Library diagnostics can contain untrusted non-UTF-8 box names.
        // Binary originals are hex; replace invalid diagnostic text at transport.
        return value.dump(-1, ' ', false, json::error_handler_t::replace);
    }
    inline json rational(const std::optional<Rational>& value) {
        return value ? json::array({value->numerator, value->denominator}) : json(nullptr);
    }
    inline json timestamp(const std::optional<Timestamp>& value) {
        return value ? json{{"ticks", value->ticks}, {"time_base", {value->time_base.numerator, value->time_base.denominator}}} : json(nullptr);
    }
    template <class T>
    inline json optional(const std::optional<T>& value) { return value ? json(*value) : json(nullptr); }
    template <class Bytes>
    inline std::string hexBytes(const Bytes& bytes) {
        constexpr char digits[] = "0123456789abcdef";
        std::string result(bytes.size() * 2, '0');
        for (size_t i = 0; i < bytes.size(); ++i) {
            result[2 * i] = digits[static_cast<uint8_t>(bytes[i]) >> 4];
            result[2 * i + 1] = digits[static_cast<uint8_t>(bytes[i]) & 15];
        }
        return result;
    }
    inline void sourceLocator(json& result, const MetadataSourceLocator* locator) {
        result["source_locator"] = locator ? json(locator->display) : json(nullptr);
        result["source_locator_bytes"] = locator ? json(hexBytes(locator->native_bytes)) : json(nullptr);
        result["source_locator_encoding"] = locator ? json(locator->encoding == MetadataPathEncoding::Utf16LE ? "utf16le" : "posix_bytes") : json(nullptr);
    }

    inline const char* metadataStatus(core::image_codecs::MetadataStatus status) {
        using core::image_codecs::MetadataStatus;
        switch (status) {
        case MetadataStatus::Absent: return "absent";
        case MetadataStatus::Collected: return "collected";
        case MetadataStatus::Limited: return "limited";
        case MetadataStatus::Malformed: return "malformed";
        case MetadataStatus::Unsupported: return "unsupported";
        case MetadataStatus::IoError: return "io_error";
        default: return "not_examined";
        }
    }
    inline const char* exifParseStatus(ExifParseStatus status) {
        switch (status) {
        case ExifParseStatus::Parsed: return "parsed";
        case ExifParseStatus::Limited: return "limited";
        case ExifParseStatus::Malformed: return "malformed";
        default: return "unsupported";
        }
    }
    inline const char* exifEnvelope(core::image_codecs::ExifEnvelope envelope) {
        using core::image_codecs::ExifEnvelope;
        switch (envelope) {
        case ExifEnvelope::JpegApp1: return "jpeg_app1";
        case ExifEnvelope::HeifOffset: return "heif_offset";
        case ExifEnvelope::PngExif: return "png_exif";
        case ExifEnvelope::JxlOffset: return "jxl_offset";
        default: return "unknown";
        }
    }
    inline json sourceExif(const ImageExifDescription& description) {
        const auto& original = description.original;
        json result{{"status", metadataStatus(original.status)}, {"scope", original.scope}, {"diagnostic", original.diagnostic}, {"binary_encoding", "hex"}, {"blocks", json::array()}};
        for (size_t i = 0; i < original.blocks.size(); ++i) {
            const auto& block = original.blocks[i];
            json item{{"envelope", exifEnvelope(block.envelope)},
                      {"image_item", optional(block.image_item)},
                      {"metadata_item", optional(block.metadata_item)},
                      {"bytes", hexBytes(block.bytes)},
                      {"interpretation", nullptr}};
            if (block.jxl_box) {
                item["representation"] = "libjxl_decoded_bytes";
                item["jxl_box"] = {{"ordinal", block.jxl_box->ordinal}, {"brotli_compressed", block.jxl_box->brotli_compressed}};
            }
            if (i < description.interpretations.size()) {
                const auto& parsed = description.interpretations[i];
                json interpretation{{"status", exifParseStatus(parsed.status)}, {"diagnostic", parsed.diagnostic}, {"entries", json::array()}};
                for (const auto& entry : parsed.entries) {
                    json rationals = json::array(), floating = json::array();
                    for (const auto& r : entry.rational_values)
                        rationals.push_back({{"numerator", r.numerator}, {"denominator", r.denominator}});
                    for (const auto value : entry.floating_values)
                        floating.push_back(std::isfinite(value) ? json(value) : json(std::isnan(value) ? "nan" : value < 0 ? "-inf"
                                                                                                                           : "+inf"));
                    interpretation["entries"].push_back({{"directory_path", entry.directory_path}, {"directory_offset", entry.directory_offset}, {"entry_index", entry.entry_index}, {"id", entry.id}, {"type", entry.type}, {"count", entry.count}, {"directory", entry.directory}, {"unsigned_values", entry.unsigned_values}, {"signed_values", entry.signed_values}, {"floating_values", floating}, {"rational_values", rationals}, {"bytes", hexBytes(entry.bytes)}});
                }
                item["interpretation"] = std::move(interpretation);
            }
            result["blocks"].push_back(std::move(item));
        }
        if (original.tiff) {
            const auto& tiff = *original.tiff;
            json archive{{"representation", "libtiff-decoded-tags-and-observed-source-ranges"},
                         {"complete_metadata_archive", false},
                         {"relocatable_exif", false},
                         {"big_tiff", tiff.big_tiff},
                         {"big_endian", tiff.big_endian},
                         {"source_ranges", json::array()},
                         {"directories", json::array()}};
            for (const auto& range : tiff.source_ranges)
                archive["source_ranges"].push_back({{"offset", range.offset}, {"bytes", hexBytes(range.bytes)}});
            for (const auto& directory : tiff.directories) {
                json node{{"offset", directory.offset}, {"parent", optional(directory.parent)}, {"kind", directory.kind}, {"tags", json::array()}};
                for (const auto& tag : directory.tags) {
                    json floating = json::array();
                    for (const auto value : tag.floating_values)
                        floating.push_back(std::isfinite(value) ? json(value) : json(std::isnan(value) ? "nan" : value < 0 ? "-inf"
                                                                                                                           : "+inf"));
                    node["tags"].push_back({{"id", tag.id}, {"type", tag.type}, {"count", tag.count}, {"unsigned_values", tag.unsigned_values}, {"signed_values", tag.signed_values}, {"floating_values", floating}, {"bytes", hexBytes(tag.bytes)}, {"decoded_storage_bytes", tag.decoded_storage_bytes}});
                }
                archive["directories"].push_back(std::move(node));
            }
            result["tiff"] = std::move(archive);
        }
        return result;
    }
    inline json description(const MediaDescription& media);
    inline json metadataProvider(const std::optional<MetadataProviderInfo>& provider) {
        return provider ? json{{"name", provider->name}, {"version", provider->version}, {"codec_api_version", provider->codec_api_version}} : json(nullptr);
    }
    inline json metadataText(const MetadataTextEntry& entry) {
        // Text presentation follows the existing UTF-8 replacement policy;
        // the hex fields retain the exact demuxer-exposed key/value bytes.
        return {{"key", entry.key}, {"value", entry.value}, {"key_bytes", hexBytes(entry.key)}, {"value_bytes", hexBytes(entry.value)}};
    }
    inline json metadataReference(const SourceMetadataReference& reference) {
        if (const auto* xmp = std::get_if<XmpBlockReference>(&reference))
            return {{"kind", "xmp_block"}, {"block", xmp->block}};
        if (const auto* exif = std::get_if<ExifEntryReference>(&reference))
            return {{"kind", "exif_entry"}, {"block", exif->block}, {"entry", exif->entry}};
        if (const auto* tiff = std::get_if<TiffTagReference>(&reference))
            return {{"kind", "tiff_tag"}, {"directory", tiff->directory}, {"tag", tiff->tag}};
        if (const auto* tag = std::get_if<ContainerTagReference>(&reference))
            return {{"kind", "container_tag"}, {"entry", tag->entry}};
        if (const auto* stream = std::get_if<StreamDescriptionReference>(&reference))
            return {{"kind", "stream_description"}, {"stream", stream->stream}};
        if (const auto* tag = std::get_if<StreamTagReference>(&reference))
            return {{"kind", "stream_tag"}, {"stream", tag->stream}, {"entry", tag->entry}};
        const auto& block = std::get<StreamSideDataReference>(reference);
        return {{"kind", "stream_side_data"}, {"stream", block.stream}, {"block", block.block}};
    }
    inline json sourceMetadata(const SourceMetadataCatalog& catalog) {
        const char* status = "unknown";
        switch (catalog.indexStatus()) {
        case MetadataIndexStatus::Complete: status = "complete"; break;
        case MetadataIndexStatus::Limited: status = "limited"; break;
        }
        const auto& xmp_blocks = catalog.imageXmp().blocks;
        const bool sidecar = !xmp_blocks.empty() && std::all_of(xmp_blocks.begin(), xmp_blocks.end(), [](const auto& block) { return block.envelope == core::image_codecs::XmpEnvelope::SidecarFile; });
        json result{{"scope", catalog.container() ? "container_stream" : sidecar ? "static_xmp_sidecar"
                                                                                 : "static_image_exif"},
                    {"index_status", status},
                    {"records", json::array()}};
        if (!catalog.container()) {
            result["image_exif"] = sourceExif(catalog.imageExif());
            const auto& xmp = catalog.imageXmp();
            json retained{{"status", metadataStatus(xmp.status)}, {"scope", xmp.scope}, {"diagnostic", xmp.diagnostic}, {"binary_encoding", "hex"}, {"xml_validation", "not_examined"}, {"extended_assembly", "not_performed"}, {"blocks", json::array()}};
            for (std::size_t index = 0; index < xmp.blocks.size(); ++index) {
                const auto& block = xmp.blocks[index];
                const auto original = catalog.xmpBytes({index});
                using core::image_codecs::XmpEnvelope;
                const char* envelope = block.envelope == XmpEnvelope::JpegApp1 ? "jpeg_app1" : block.envelope == XmpEnvelope::JpegExtendedApp1   ? "jpeg_extended_app1"
                                                                                           : block.envelope == XmpEnvelope::PngInternationalText ? "png_itxt"
                                                                                           : block.envelope == XmpEnvelope::TiffTag              ? "tiff_tag700"
                                                                                           : block.envelope == XmpEnvelope::HeifMime             ? "heif_mime"
                                                                                           : block.envelope == XmpEnvelope::ExrString            ? "exr_string"
                                                                                           : block.envelope == XmpEnvelope::SidecarFile          ? "xmp_sidecar"
                                                                                                                                                 : "jxl_xml";
                json payload = nullptr;
                if (const auto view = catalog.xmpPayloadBytes({index}))
                    payload = hexBytes(*view);
                retained["blocks"].push_back({{"envelope", envelope}, {"bytes", original ? json(hexBytes(*original)) : json(nullptr)}, {"status", metadataStatus(block.status)}, {"diagnostic", block.diagnostic}, {"crc_valid", optional(block.crc_valid)}, {"payload_offset", block.payload_offset}, {"payload_kind", block.envelope == XmpEnvelope::JpegExtendedApp1 ? "extended_segment" : "packet"}, {"compressed", block.compressed}, {"payload_bytes", std::move(payload)}});
                if (block.heif_item) {
                    const auto& item = *block.heif_item;
                    retained["blocks"].back()["representation"] = "libheif_decoded_bytes";
                    retained["blocks"].back()["heif_item"] = {{"image_item", item.image_item}, {"metadata_item", item.metadata_item}, {"content_type", item.content_type}, {"content_type_bytes", hexBytes(item.content_type)}, {"content_encoding", item.content_encoding}, {"content_encoding_bytes", hexBytes(item.content_encoding)}};
                }
                if (block.jxl_box) {
                    retained["blocks"].back()["representation"] = "libjxl_decoded_bytes";
                    retained["blocks"].back()["jxl_box"] = {{"ordinal", block.jxl_box->ordinal}, {"brotli_compressed", block.jxl_box->brotli_compressed}};
                }
                if (block.tiff_tag) {
                    retained["blocks"].back()["representation"] = "libtiff_decoded_bytes";
                    const auto reference = *block.tiff_tag;
                    retained["blocks"].back()["tiff_tag"] = {{"directory", reference.directory}, {"tag", reference.tag}, {"directory_offset", catalog.imageExif().original.tiff->directories[reference.directory].offset}};
                }
            }
            result["image_xmp"] = std::move(retained);
        }
        if (catalog.container()) {
            result["description"] = description(*catalog.container());
            result["source_metadata"] = nullptr;
            if (catalog.container()->source_metadata) {
                const auto& metadata = *catalog.container()->source_metadata;
                json source{{"limited", metadata.limited}, {"binary_encoding", "hex"}, {"tags", json::array()}, {"streams", json::array()}};
                source["provider"] = metadataProvider(metadata.provider);
                for (const auto& tag : metadata.tags)
                    source["tags"].push_back(metadataText(tag));
                for (const auto& stream : metadata.streams) {
                    json node{{"stream_index", stream.stream_index}, {"tags", json::array()}, {"coded_side_data", json::array()}};
                    for (const auto& tag : stream.tags)
                        node["tags"].push_back(metadataText(tag));
                    for (const auto& block : stream.coded_side_data)
                        node["coded_side_data"].push_back({{"ffmpeg_type", block.type}, {"bytes", hexBytes(block.bytes)}});
                    source["streams"].push_back(std::move(node));
                }
                result["source_metadata"] = std::move(source);
            }
        }
        sourceLocator(result, catalog.sourceLocator() ? &*catalog.sourceLocator() : nullptr);
        result["identity_scope"] = "in_memory_observation";
        for (const auto& reference : catalog.records())
            result["records"].push_back(metadataReference(reference));
        return result;
    }
    inline json metadataSummary(const MetadataSummary& summary) {
        const auto scope = summary.scope == MetadataSummaryScope::StreamProperties ? "static_stream_properties" : summary.scope == MetadataSummaryScope::ImageProperties ? "static_image_properties"
                                                                                                                                                                         : "unknown";
        json result{{"scope", scope}, {"limited", summary.limited}, {"facts", json::array()}};
        std::vector<const XmpPacketAssembly*> assemblies;
        const auto add_assembly = [&](const std::shared_ptr<const XmpPacketAssembly>& value) {
            if (!value || std::find(assemblies.begin(), assemblies.end(), value.get()) != assemblies.end())
                return;
            assemblies.push_back(value.get());
            if (!result.contains("xmp_assemblies"))
                result["xmp_assemblies"] = json::array();
            json item{{"guid", value->guid}, {"declared_bytes", value->declared_bytes}, {"md5_verified", value->md5_verified}, {"standard_source", value->standard_source ? metadataReference(value->standard_source->reference) : json(nullptr)}, {"fragments", json::array()}};
            for (const auto& fragment : value->fragments)
                item["fragments"].push_back({{"source", metadataReference(fragment.source.reference)},
                                             {"offset", fragment.offset},
                                             {"bytes", fragment.bytes}});
            result["xmp_assemblies"].push_back(std::move(item));
        };
        for (const auto& fact : summary.facts) {
            json value;
            std::visit([&](const auto& scalar) {
                using T = std::decay_t<decltype(scalar)>;
                if constexpr (std::is_same_v<T, ExifRational>)
                    value = {{"numerator", scalar.numerator}, {"denominator", scalar.denominator}};
                else if constexpr (std::is_same_v<T, double>)
                    value = std::isfinite(scalar) ? json(scalar) : json(std::isnan(scalar) ? "nan" : scalar < 0 ? "-inf"
                                                                                                                : "+inf");
                else
                    value = scalar;
            },
                       fact.value);
            const char* state = "unknown";
            switch (fact.state) {
            case MetadataValueState::Present: state = "present"; break;
            case MetadataValueState::Absent: state = "absent"; break;
            case MetadataValueState::Invalid: state = "invalid"; break;
            case MetadataValueState::Unsupported: state = "unsupported"; break;
            }
            const char* origin = "unknown";
            switch (fact.origin) {
            case MetadataValueOrigin::InterpretedSource: origin = "interpreted_source"; break;
            case MetadataValueOrigin::DemuxerObservation: origin = "demuxer_observation"; break;
            case MetadataValueOrigin::Derived: origin = "derived"; break;
            }
            result["facts"].push_back({{"semantic", fact.semantic}, {"value", std::move(value)}, {"unit", metadataUnitId(fact.unit)}, {"state", state}, {"origin", origin}, {"temporal_scope", "static"}, {"source", metadataReference(fact.source.reference)}});
            if (summary.scope == MetadataSummaryScope::ImageProperties) {
                auto& item = result["facts"].back();
                item["inputs"] = json::array();
                for (const auto& input : fact.inputs)
                    item["inputs"].push_back(metadataReference(input.reference));
                item["derivation"] = fact.derivation;
                item["diagnostic"] = fact.diagnostic;
                item["ambiguous"] = fact.ambiguous;
                const auto location = [](const XmpPropertyLocation& value) {
                    json encoded{{"namespace", value.field ? value.field->namespace_uri : std::string_view{}}, {"name", value.field ? value.field->name : std::string_view{}}, {"description", value.description}, {"ordinal", value.ordinal}};
                    if (!value.subject.empty())
                        encoded["rdf_about"] = value.subject;
                    return encoded;
                };
                if (fact.xmp) {
                    item["xmp_property"] = location(fact.xmp->property);
                    item["xmp_inputs"] = json::array();
                    for (std::size_t i = 0; i < fact.xmp->inputs.size(); ++i) {
                        auto input_location = location(fact.xmp->inputs[i]);
                        if (i < fact.inputs.size()) {
                            const auto* own = std::get_if<XmpBlockReference>(&fact.source.reference);
                            const auto* input = std::get_if<XmpBlockReference>(&fact.inputs[i].reference);
                            if (!own || !input || own->block != input->block || fact.source.observation != fact.inputs[i].observation)
                                input_location["source"] = metadataReference(fact.inputs[i].reference);
                        }
                        item["xmp_inputs"].push_back(std::move(input_location));
                    }
                    if (fact.xmp->assembly) {
                        const auto& assembly = *fact.xmp->assembly;
                        add_assembly(fact.xmp->assembly);
                        item["xmp_packet_kind"] = fact.xmp->extended_packet ? "jpeg_extended_assembly" : "retained_packet";
                        item["xmp_assembly"] = {{"guid", assembly.guid},
                                                {"source", assembly.fragments.empty() ? json(nullptr) : metadataReference(assembly.fragments.front().source.reference)}};
                    }
                }
            }
        }
        if (!summary.xmp_packets.empty()) {
            result["xmp_packets"] = json::array();
            for (const auto& packet : summary.xmp_packets) {
                const char* state = packet.state == XmpPacketState::Parsed      ? "parsed"
                                    : packet.state == XmpPacketState::Malformed ? "malformed"
                                    : packet.state == XmpPacketState::Limited   ? "limited"
                                                                                : "unsupported";
                result["xmp_packets"].push_back({{"source", metadataReference(packet.source.reference)},
                                                 {"state", state},
                                                 {"diagnostic", packet.diagnostic}});
                if (packet.assembly) {
                    add_assembly(packet.assembly);
                    result["xmp_packets"].back()["extended_xmp"] = packet.assembly->guid;
                }
            }
        }
        return result;
    }
    inline const char* streamKind(StreamKind kind) {
        switch (kind) {
        case StreamKind::Video: return "video";
        case StreamKind::Audio: return "audio";
        case StreamKind::Subtitle: return "subtitle";
        case StreamKind::Data: return "data";
        case StreamKind::Attachment: return "attachment";
        default: return "unknown";
        }
    }
    inline const char* orientationSource(OrientationSource source) {
        switch (source) {
        case OrientationSource::RotateTag: return "rotate_tag";
        case OrientationSource::DisplayMatrix: return "display_matrix";
        default: return "none";
        }
    }
    inline json djiSample(const DjiSample& sample) {
        json result = {{"sequence", sample.sequence}, {"camera_timestamp", sample.camera_timestamp}, {"iso", optional(sample.iso)}, {"exposure_time_ratio", optional(sample.exposure_time_ratio)}, {"white_balance_cct", optional(sample.white_balance_cct)}, {"quaternion_wxyz", optional(sample.quaternion_wxyz)}, {"accelerometer_xyz", optional(sample.accelerometer_xyz)}, {"gps_status", optional(sample.gps_status)}};
        if (sample.gps_position) {
            const auto& position = *sample.gps_position;
            result["gps_position"] = {{"latitude_deg", position.latitude_deg}, {"longitude_deg", position.longitude_deg}};
            if (position.absolute_altitude_mm)
                result["gps_position"]["absolute_altitude_mm"] = *position.absolute_altitude_mm;
        }
        if (sample.relative_altitude_mm)
            result["relative_altitude_mm"] = *sample.relative_altitude_mm;
        return result;
    }
    inline json djiMetadata(const std::vector<DjiSample>& samples) {
        json result{{"samples", json::array()}};
        for (const auto& sample : samples)
            result["samples"].push_back(djiSample(sample));
        return result;
    }
    inline json djiFrameBinding(const DjiFrameMetadata& binding) {
        return {{"policy", "dji-exact-pts-v1"}, {"stream_index", binding.streamIndex()}};
    }
    inline json djiFrameSample(const DjiFrameSample& sample) {
        return {{"pts", timestamp(sample.pts)}, {"source_offset", optional(sample.source_offset)}, {"bytes", hexBytes(sample.bytes)}, {"metadata", djiSample(sample.metadata)}};
    }
    inline Result<json> djiFrameLookup(const DjiFrameMetadata& binding, Timestamp query) {
        const auto match = binding.lookup(query);
        if (!match)
            return match.error();
        auto result = djiFrameBinding(binding);
        result["query"] = timestamp(query);
        result["match"] = *match ? djiFrameSample(binding.samples()[**match]) : json(nullptr);
        return result;
    }
    inline json gpmfMetadata(const std::vector<GpmfPacket>& packets) {
        json result{{"packets", json::array()}};
        for (const auto& packet : packets) {
            json streams = json::array();
            for (const auto& stream : packet.streams) {
                if (stream.unsupported_reason) {
                    streams.push_back({{"key", stream.key}, {"status", "unsupported"}, {"reason", *stream.unsupported_reason}});
                    continue;
                }
                json values = json::array();
                for (std::size_t i = 0; i < stream.values.size(); i += stream.components) {
                    json row = json::array();
                    for (std::size_t j = 0; j < stream.components; ++j)
                        row.push_back(stream.values[i + j]);
                    values.push_back(std::move(row));
                }
                json units = json::array(), unit_bytes = json::array();
                for (const auto& unit : stream.units) {
                    std::string_view label = unit;
                    while (!label.empty() && label.back() == '\0')
                        label.remove_suffix(1);
                    std::string display;
                    if (stream.units_latin1) {
                        for (const unsigned char byte : label) {
                            if (byte >= 0x80) {
                                display += static_cast<char>(0xc0 | (byte >> 6));
                                display += static_cast<char>(0x80 | (byte & 0x3f));
                            } else {
                                display += static_cast<char>(byte);
                            }
                        }
                    } else {
                        display = label;
                    }
                    units.push_back(std::move(display));
                    unit_bytes.push_back(hexBytes(unit));
                }
                json item{{"key", stream.key}, {"device_id", optional(stream.device_id)}, {"device_name", stream.device_name}, {"device_name_bytes", hexBytes(stream.device_name)}, {"name", stream.name}, {"name_bytes", hexBytes(stream.name)}, {"units", std::move(units)}, {"units_bytes", std::move(unit_bytes)}, {"orientation_in", stream.orientation_in}, {"orientation_in_bytes", hexBytes(stream.orientation_in)}, {"orientation_out", stream.orientation_out}, {"orientation_out_bytes", hexBytes(stream.orientation_out)}, {"total_samples", optional(stream.total_samples)}, {"sensor_timestamp", optional(stream.sensor_timestamp)}, {"samples", std::move(values)}};
                if (!stream.calibration_matrix.empty())
                    item["calibration_matrix"] = stream.calibration_matrix;
                if (stream.key == "GPS5") {
                    item["gps_fix"] = optional(stream.gps_fix);
                    item["gps_precision_raw"] = optional(stream.gps_precision);
                    item["gps_utc"] = stream.gps_utc;
                    item["gps_utc_bytes"] = hexBytes(stream.gps_utc);
                }
                streams.push_back(std::move(item));
            }
            result["packets"].push_back({{"pts", timestamp(packet.pts)}, {"duration", timestamp(packet.duration)}, {"streams", std::move(streams)}});
        }
        return result;
    }
    inline json timedMetadata(const TimedMetadataObservation& observation) {
        json result{{"scope", "demuxed_timed_packets"}, {"interpretation", "not_performed"}, {"provider", metadataProvider(observation.provider)}, {"stream_index", observation.stream_index}, {"codec_tag", observation.codec_tag}, {"extradata", hexBytes(observation.extradata)}, {"packets", json::array()}};
        for (const auto& packet : observation.packets) {
            json side = json::array();
            for (const auto& block : packet.side_data)
                side.push_back({{"ffmpeg_type", block.type}, {"bytes", hexBytes(block.bytes)}});
            result["packets"].push_back({{"pts", timestamp(packet.pts)}, {"dts", timestamp(packet.dts)}, {"duration", timestamp(packet.duration)}, {"source_offset", optional(packet.source_offset)}, {"ffmpeg_flags", packet.flags}, {"bytes", hexBytes(packet.bytes)}, {"side_data", std::move(side)}});
        }
        return result;
    }
    inline json description(const MediaDescription& media) {
        json result{{"container", media.container}, {"stream_info_probed", media.stream_info_probed}, {"start", timestamp(media.start)}, {"duration", timestamp(media.duration)}, {"selected_video_stream", optional(media.selected_video_stream)}, {"streams", json::array()}};
        for (const auto& s : media.streams) {
            result["streams"].push_back({{"index", s.index}, {"kind", streamKind(s.kind)}, {"codec", s.codec}, {"width", optional(s.width)}, {"height", optional(s.height)}, {"pixel_format", optional(s.pixel_format)}, {"time_base", rational(s.time_base)}, {"nominal_frame_rate", rational(s.nominal_frame_rate)}, {"average_frame_rate", rational(s.average_frame_rate)}, {"sample_aspect_ratio", rational(s.sample_aspect_ratio)}, {"start", timestamp(s.start)}, {"duration", timestamp(s.duration)}, {"declared_frame_count", optional(s.declared_frame_count)}, {"attached_picture", s.attached_picture}, {"default_disposition", s.default_disposition}, {"color", {{"primaries", optional(s.color.primaries)}, {"transfer", optional(s.color.transfer)}, {"matrix", optional(s.color.matrix)}, {"range", optional(s.color.range)}, {"component_depth", optional(s.color.component_depth)}}}, {"orientation", {{"source", orientationSource(s.orientation.source)}, {"rotate_tag", optional(s.orientation.rotate_tag)}, {"display_matrix", optional(s.orientation.display_matrix)}, {"clockwise_degrees", optional(s.orientation.clockwise_degrees)}, {"reflected", optional(s.orientation.reflected)}}}});
            if (s.orientation.rotate_tag_limited)
                result["streams"].back()["orientation"]["rotate_tag_limited"] = true;
        }
        if (media.timed_metadata)
            result["timed_metadata"] = timedMetadata(*media.timed_metadata);
        return result;
    }

    // Append IMU samples one at a time so large observations never build a JSON tree of samples.
    inline std::string dumpProbeDescription(const json& description, const MediaDescription& media) {
        auto result = dump(description);
        if (!media.insta360_imu && !media.insta360_scaled_imu)
            return result;
        result.pop_back();
        const auto appendSamples = [&](const auto& samples, std::string_view key, const char* acceleration_key,
                                       const char* velocity_key, auto acceleration, auto velocity) {
            result += ",\"";
            result += key;
            result += "\":[";
            for (const auto& sample : samples) {
                if (result.back() != '[')
                    result += ',';
                result += dump(json{{"device_tick", sample.device_tick}, {acceleration_key, sample.*acceleration}, {velocity_key, sample.*velocity}});
            }
            result += ']';
        };
        if (media.insta360_imu)
            appendSamples(*media.insta360_imu, "insta360_imu", "acceleration_counts", "angular_velocity_counts",
                          &Insta360ImuSample::acceleration_counts, &Insta360ImuSample::angular_velocity_counts);
        if (media.insta360_scaled_imu)
            appendSamples(*media.insta360_scaled_imu, "insta360_scaled_imu", "acceleration_g", "angular_velocity_rad_s",
                          &Insta360ScaledImuSample::acceleration_g, &Insta360ScaledImuSample::angular_velocity_rad_s);
        result += '}';
        return result;
    }

    inline json sourceMetadataResult(const SourceMetadataCatalog& catalog, const MetadataSummary& summary) {
        return {{"schema_version", 1}, {"success", true}, {"metadata", sourceMetadata(catalog)}, {"summary", metadataSummary(summary)}};
    }
    inline json sourceSidecarMetadataResult(const SourceSidecarMetadata& sidecar, const MetadataSummary& summary) {
        auto result = sourceMetadataResult(sidecar.catalog, summary);
        result["association"] = {{"image", sidecar.image.display},
                                 {"image_bytes", hexBytes(sidecar.image.native_bytes)},
                                 {"image_encoding", sidecar.image.encoding == MetadataPathEncoding::Utf16LE ? "utf16le" : "posix_bytes"},
                                 {"naming", sidecar.naming == XmpSidecarNaming::ImageFilename ? "image_filename_plus_xmp" : "image_stem_plus_xmp"},
                                 {"verification", "explicit_filenames"}};
        return result;
    }

    inline std::string sourceSidecarMetadataJson(const SourceSidecarMetadata& sidecar, const MetadataSummary& summary) {
        return dump(sourceSidecarMetadataResult(sidecar, summary));
    }
    inline bool writeSourceSidecarMetadataJson(std::ostream& stream, const SourceSidecarMetadata& sidecar, const MetadataSummary& summary) {
        const auto output = sourceSidecarMetadataJson(sidecar, summary);
        stream.write(output.data(), static_cast<std::streamsize>(output.size()));
        return static_cast<bool>(stream);
    }
    inline json srtCue(const SrtCue& cue) {
        json facts = json::array();
        for (const auto& fact : cue.facts)
            facts.push_back({{"semantic", fact.semantic}, {"unit", fact.unit}, {"value", optional(fact.value)}, {"state", fact.value ? "present" : "invalid"}, {"ambiguous", fact.ambiguous}, {"source_offset", fact.offset}, {"text_bytes", fact.bytes}});
        return {{"profile", cue.dji_bracket_profile ? "dji_bracket_fields_v1" : "raw_text"}, {"sample_kind", cue.start_milliseconds == cue.end_milliseconds ? "point" : "interval"}, {"start_ms", cue.start_milliseconds}, {"end_ms", cue.end_milliseconds}, {"source_offset", cue.source_offset}, {"text", cue.text}, {"text_bytes", hexBytes(cue.text)}, {"facts", std::move(facts)}};
    }
    inline bool writeSrtMetadataJson(std::ostream& stream, const SrtMetadataCatalog& catalog) {
        // Retain one cue DOM at a time; shared dump owns escaping and formatting.
        stream << "{\"cues\":[";
        bool first = true;
        for (const auto& cue : catalog.cues()) {
            if (!first)
                stream.put(',');
            first = false;
            stream << dump(srtCue(cue));
        }
        json rest{{"schema_version", 1}, {"success", true}, {"scope", "timed_srt"}, {"parser", "srt"}, {"interpreter", "dji_bracket_fields_v1"}, {"original_bytes", hexBytes(catalog.originalBytes())}};
        sourceLocator(rest, &catalog.source());
        stream << "]," << dump(rest).substr(1);
        return static_cast<bool>(stream);
    }
    inline Result<std::string> srtMetadataJson(const SrtMetadataCatalog& catalog) {
        std::ostringstream stream;
        if (!writeSrtMetadataJson(stream, catalog))
            return make_error({.code = ErrorCode::ResourceExhausted, .domain = ErrorDomain::IO, .detail = "SRT metadata JSON string allocation failed", .detection = LFS_SOURCE_SITE_CURRENT()});
        return std::move(stream).str();
    }
    inline json srtFrameBinding(const SrtFrameMetadata& binding, std::string_view policy) {
        json result{{"policy", policy}, {"offset_ms", binding.offset_milliseconds}, {"point_tolerance_ms", optional(binding.point_tolerance_milliseconds)}};
        sourceLocator(result, &binding.catalog.source());
        return result;
    }
    inline Result<json> srtLookup(const SrtMetadataCatalog& catalog, Timestamp timestamp, std::int64_t offset, std::optional<std::int64_t> tolerance = std::nullopt) {
        const auto match = catalog.lookup(timestamp, offset, tolerance);
        if (!match)
            return match.error();
        auto query = json_detail::timestamp(timestamp);
        query["offset_ms"] = offset;
        query["point_tolerance_ms"] = optional(tolerance);
        json result{{"schema_version", 1}, {"success", true}, {"query", std::move(query)}, {"match", nullptr}};
        sourceLocator(result, &catalog.source());
        if (*match)
            result["match"] = {{"cue", **match}, {"metadata", srtCue(catalog.cues()[**match])}};
        return result;
    }
    inline void appendXmlText(std::string& output, std::string_view text) {
        for (const auto c : text) {
            if (c == '&')
                output += "&amp;";
            else if (c == '<')
                output += "&lt;";
            else if (c == '>')
                output += "&gt;";
            else
                output += c;
        }
    }
    // The DOM is built from our bounded source catalog, not arbitrary nested JSON.
    // Let the JSON library format every key/scalar (including replacement UTF-8).
    // Count the XML-escaped output first, then allocate exactly once. Neither
    // pass retains a second complete JSON serialization alongside the XML.
    inline std::optional<std::string> sourceMetadataXmlProperty(const json& value, std::size_t max_value_bytes, std::string_view name = "SourceMetadata") {
        const auto visit = [&](const auto& self, const json& node, auto&& emit) -> bool {
            if (node.is_object()) {
                if (!emit("{"))
                    return false;
                bool first = true;
                for (const auto& item : node.items()) {
                    if ((!first && !emit(",")) ||
                        !emit(json(item.key()).dump(-1, ' ', true, json::error_handler_t::replace)) ||
                        !emit(":") || !self(self, item.value(), emit))
                        return false;
                    first = false;
                }
                return emit("}");
            }
            if (node.is_array()) {
                if (!emit("["))
                    return false;
                bool first = true;
                for (const auto& item : node) {
                    if ((!first && !emit(",")) || !self(self, item, emit))
                        return false;
                    first = false;
                }
                return emit("]");
            }
            return emit(node.dump(-1, ' ', true, json::error_handler_t::replace));
        };
        std::size_t bytes = 0;
        const auto count = [&](std::string_view part) {
            for (const auto c : part) {
                const std::size_t size = c == '&' ? 5 : c == '<' || c == '>' ? 4
                                                                             : 1;
                if (size > max_value_bytes - bytes)
                    return false;
                bytes += size;
            }
            return true;
        };
        if (!visit(visit, value, count))
            return std::nullopt;
        const auto prefix = "<lfs:" + std::string(name) + ">", suffix = "</lfs:" + std::string(name) + ">";
        std::string result;
        if (bytes > result.max_size() - prefix.size() - suffix.size())
            return std::nullopt;
        result.reserve(prefix.size() + bytes + suffix.size());
        result += prefix;
        const auto append = [&](std::string_view part) {
            appendXmlText(result, part);
            return true;
        };
        visit(visit, value, append);
        result += suffix;
        return result;
    }
} // namespace lfs::media::json_detail
