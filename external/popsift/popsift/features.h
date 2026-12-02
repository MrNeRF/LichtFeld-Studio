/*
 * Copyright 2017, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#pragma once

#include "sift_constants.h"

#include <iostream>
#include <vector>

namespace popsift {

    struct Descriptor; // float features[128];

    /**
     * @brief This is a data structure that is returned to a calling program.
     * The xpos/ypos information in feature is scale-adapted.
     */
    struct Feature {
        int debug_octave;
        int debug_level;
        // Atlas coordinate represented without cancellation. xbase/ybase are
        // scale-adapted exact integer-grid locations; xfrac/yfrac retain the
        // corresponding localized subpixel offsets.
        float xbase;
        float ybase;
        float xfrac;
        float yfrac;
        float xpos;
        float ypos;
        /// scale
        float sigma;
        /// number of this extremum's orientations
        /// remaining entries in desc are 0
        int num_ori;
        float orientation[ORIENTATION_MAX_COUNT];
        Descriptor* desc[ORIENTATION_MAX_COUNT];

        void print(std::ostream& ostr, bool write_as_uchar) const;
    };

    std::ostream& operator<<(std::ostream& ostr, const Feature& feature);

    class FeaturesBase {
        int _num_ext;
        int _num_ori;
        int _num_dropped;
        int _num_filtered;
        double _upload_ms;
        double _pyramid_ms;
        double _feature_ms;
        double _download_ms;

    public:
        FeaturesBase();
        virtual ~FeaturesBase();

        inline int size() const { return _num_ext; }
        inline int getFeatureCount() const { return _num_ext; }
        inline int getDescriptorCount() const { return _num_ori; }
        inline int getDroppedExtremaCount() const { return _num_dropped; }
        inline int getFilteredExtremaCount() const { return _num_filtered; }
        inline double getUploadMilliseconds() const { return _upload_ms; }
        inline double getPyramidMilliseconds() const { return _pyramid_ms; }
        inline double getFeatureMilliseconds() const { return _feature_ms; }
        inline double getDownloadMilliseconds() const { return _download_ms; }

        inline void setFeatureCount(int num_ext) { _num_ext = num_ext; }
        inline void setDescriptorCount(int num_ori) { _num_ori = num_ori; }
        inline void setDroppedExtremaCount(int num) { _num_dropped = num; }
        inline void setFilteredExtremaCount(int num) { _num_filtered = num; }
        inline void setStageMilliseconds(double upload, double pyramid, double feature, double download) {
            _upload_ms = upload;
            _pyramid_ms = pyramid;
            _feature_ms = feature;
            _download_ms = download;
        }
    };

    /**
     * @brief This is a data structure that is returned to a calling program.
     * _ori is a transparent flat memory holding descriptors
     * that are referenced by the extrema.
     *
     * Note that the current data structures do not allow to match
     * Descriptors in the transparent array with their extrema except
     * for brute force.
     *
     * Note: FeaturesHost is typedef'd to its older name Features
     */
    class FeaturesHost : public FeaturesBase {
        Feature* _ext;
        Descriptor* _ori;

    public:
        FeaturesHost();
        FeaturesHost(int num_ext, int num_ori);
        ~FeaturesHost() override;

        typedef Feature* F_iterator;
        typedef const Feature* F_const_iterator;

        inline F_iterator begin() { return _ext; }
        inline F_const_iterator begin() const { return _ext; }
        inline F_iterator end() { return &_ext[size()]; }
        inline F_const_iterator end() const { return &_ext[size()]; }

        void reset(int num_ext, int num_ori);
        void pin();
        void unpin();

        inline Feature* getFeatures() { return _ext; }
        inline const Feature* getFeatures() const { return _ext; }
        inline Descriptor* getDescriptors() { return _ori; }
        inline const Descriptor* getDescriptors() const { return _ori; }

        void print(std::ostream& ostr, bool write_as_uchar) const;

    protected:
        friend class Pyramid;
    };

    using Features = FeaturesHost;

    std::ostream& operator<<(std::ostream& ostr, const FeaturesHost& feature);

    class FeaturesDev : public FeaturesBase {
        Feature* _ext;
        Descriptor* _ori;
        int* _rev; // the reverse map from descriptors to extrema

    public:
        FeaturesDev();
        FeaturesDev(int num_ext, int num_ori);
        ~FeaturesDev() override;

        void reset(int num_ext, int num_ori);

        void match(FeaturesDev* other);

        inline Feature* getFeatures() { return _ext; }
        inline Descriptor* getDescriptors() { return _ori; }
        inline int* getReverseMap() { return _rev; }
    };

} // namespace popsift
