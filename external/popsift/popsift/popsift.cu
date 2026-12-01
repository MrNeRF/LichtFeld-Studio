/*
 * Copyright 2016, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cmath>
#include <chrono>
#include <cstring>
#include "popsift.h"

#include "gauss_filter.h"
#include "sift_config.h"
#include "sift_pyramid.h"
#include "common/debug_macros.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace std;

PopSift::PopSift( const popsift::Config& config, popsift::Config::ProcessingMode mode, ImageMode imode, int device )
    : _image_mode( imode )
    , _device(device)
{
    cudaSetDevice(_device);
    configure(config);

    if( imode == ByteImages )
    {
        _pipe._unused.push( new popsift::Image);
        _pipe._unused.push( new popsift::Image);
    }
    else
    {
        _pipe._unused.push( new popsift::ImageFloat );
        _pipe._unused.push( new popsift::ImageFloat );
    }

    _pipe._thread_stage1.reset( new std::thread( &PopSift::uploadImages, this ));
    if( mode == popsift::Config::ExtractingMode )
        _pipe._thread_stage2.reset( new std::thread( &PopSift::extractDownloadLoop, this ));
    else
        _pipe._thread_stage2.reset( new std::thread( &PopSift::matchPrepareLoop, this ));
}

PopSift::PopSift( ImageMode imode, int device )
    : _image_mode( imode )
    , _device(device)
{
    cudaSetDevice(_device);

    if( imode == ByteImages )
    {
        _pipe._unused.push( new popsift::Image);
        _pipe._unused.push( new popsift::Image);
    }
    else
    {
        _pipe._unused.push( new popsift::ImageFloat );
        _pipe._unused.push( new popsift::ImageFloat );
    }

    _pipe._thread_stage1.reset( new std::thread( &PopSift::uploadImages, this ));
    _pipe._thread_stage2.reset( new std::thread( &PopSift::extractDownloadLoop, this ));
}

PopSift::~PopSift()
{
    if(_isInit)
    {
        uninit();
    }
}

bool PopSift::configure( const popsift::Config& config, bool /*force*/ )
{
    if( _pipe._pyramid != nullptr ) {
        return false;
    }

    _config = config;
    _config.levels = max( 2, config.levels );

    return true;
}

void PopSift::setPeakThreshold( float threshold )
{
    _config.setThreshold( threshold );
    if( _config.getPeakThreshold() != _shadow_config.getPeakThreshold() ) {
        popsift::init_constants(  _config.sigma,
                                  _config.levels,
                                  _config.getPeakThreshold(),
                                  _config._edge_limit,
                                  _config.getMaxExtrema(),
                                  _config.getNormalizationMultiplier() );
        _shadow_config = _config;
    }
}

bool PopSift::applyConfiguration(bool force)
{
    if( force || ( _config  != _shadow_config ) )
    {
        popsift::init_filter( _config,
                              _config.sigma,
                              _config.levels );
        popsift::init_constants(  _config.sigma,
                                  _config.levels,
                                  _config.getPeakThreshold(),
                                  _config._edge_limit,
                                  _config.getMaxExtrema(),
                                  _config.getNormalizationMultiplier() );
    }
    _shadow_config = _config;
    return true;
}

void PopSift::private_apply_scale_factor( int& w, int& h )
{
    /* up=-1 -> scale factor=2
     * up= 0 -> scale factor=1
     * up= 1 -> scale factor=0.5
     */
    float upscaleFactor = _config.getUpscaleFactor();
    float scaleFactor = 1.0f / powf( 2.0f, -upscaleFactor );

    if( _config.octaves < 0 ) {
        int oct = max(int (floor( logf( (float)min( w, h ) )
                            / logf( 2.0f ) ) - 3.0f + scaleFactor ), 1);
        _config.octaves = oct;
    }

    w = ceilf( w * scaleFactor );
    h = ceilf( h * scaleFactor );
}

bool PopSift::private_init( int w, int h )
{
    Pipe& p = _pipe;

    private_apply_scale_factor( w, h );

    if( p._pyramid != nullptr ) {
        p._pyramid->resetDimensions( _config, w, h );
        return true;
    }

    p._pyramid = new popsift::Pyramid( _config, w, h );

    cudaDeviceSynchronize();

    return true;
}

bool PopSift::private_uninit()
{
    Pipe& p = _pipe;

    delete p._pyramid;
    p._pyramid = nullptr;

    return true;
}

void PopSift::uninit( )
{
    if(!_isInit)
    {
        std::cerr << "[warning] Attempt to release resources from an uninitialized instance" << std::endl;
        return;
    }
    _pipe.uninit();

    _isInit = false;
}

PopSift::AllocTest PopSift::testTextureFit( int width, int height )
{
    const bool warn = popsift::cuda::device_prop_t::dont_warn;
    bool retval = _device_properties.checkLimit_2DtexLinear( width,
                                                        height,
                                                        warn );
    if( !retval )
    {
        return AllocTest::ImageExceedsLinearTextureLimit;
    }


    /* Scale the width and height - we need that size for the largest
     * octave. */
    private_apply_scale_factor( width, height );

    /* _config.level does not contain the 3 blur levels beyond the first
     * that is required for downscaling to the following octave.
     * We need all layers to check if we can support enough layers.
     */
    int depth = _config.levels + 3;

    retval = _device_properties.checkLimit_2DsurfLayered( width,
                                                          height,
                                                          depth,
                                                          warn );

    return (retval ? AllocTest::Ok : AllocTest::ImageExceedsLayeredSurfaceLimit);
}

std::string PopSift::testTextureFitErrorString( AllocTest err, int width, int height )
{
    ostringstream ostr;

    switch( err )
    {
        case AllocTest::Ok :
            ostr << "?    No error." << endl;
            break;
        case AllocTest::ImageExceedsLinearTextureLimit :
            _device_properties.checkLimit_2DtexLinear( width, height, false );
            ostr << "E    Cannot load unscaled image. " << endl
                 << "E    It exceeds the max CUDA linear texture size. " << endl
                 << "E    Max is (" << width << "," << height << ")" << endl;
            break;
        case AllocTest::ImageExceedsLayeredSurfaceLimit :
            {
                const float upscaleFactor = _config.getUpscaleFactor();
                const float scaleFactor = 1.0f / powf( 2.0f, -upscaleFactor );
                int w = ceilf( width  * scaleFactor );
                int h = ceilf( height * scaleFactor );
                int d = _config.levels + 3;

                _device_properties.checkLimit_2DsurfLayered( w, h, d, false );

                w = w / scaleFactor;
                h = h / scaleFactor;
                ostr << "E    Cannot use"
                     << (upscaleFactor==1 ? " default " : " ")
                     << "downscaling factor " << -upscaleFactor
                     << " (i.e. upscaling by " << pow(2,upscaleFactor) << "). "
                     << endl
                     << "E    It exceeds the max CUDA layered surface size. " << endl
                     << "E    Change downscaling to fit into (" << w << "," << h
                     << ") with " << (d-3) << " levels per octave." << endl;
            }
            break;
        default:
            ostr << "E    Programming error, please report." << endl;
            break;
    }
    return ostr.str();
}


SiftJob* PopSift::enqueue( int                  w,
                           int                  h,
                           const unsigned char* imageData )
{
    if( _image_mode != ByteImages )
    {
        stringstream ss;
        ss << "Image mode error" << endl
           << "E    Cannot load byte images into a PopSift pipeline configured for float images";
        POP_FATAL(ss.str());
    }

    AllocTest a = testTextureFit( w, h );
    if( a != AllocTest::Ok )
    {
        cerr << __FILE__ << ":" << __LINE__ << " Image too large" << endl
             << testTextureFitErrorString( a,w,h );
        return nullptr;
    }

    SiftJob* job = new SiftJob( w, h, imageData );
    _pipe._queue_stage1.push( job );
    return job;
}

SiftJob* PopSift::enqueue( int          w,
                           int          h,
                           const float* imageData )
{
    if( _image_mode != FloatImages )
    {
        stringstream ss;
        ss << "Image mode error" << endl
           << "E    Cannot load float images into a PopSift pipeline configured for byte images";
        POP_FATAL(ss.str());
    }

    AllocTest a = testTextureFit( w, h );
    if( a != AllocTest::Ok )
    {
        cerr << __FILE__ << ":" << __LINE__ << " Image too large" << endl
             << testTextureFitErrorString( a,w,h );
        return nullptr;
    }

    SiftJob* job = new SiftJob( w, h, imageData );
    _pipe._queue_stage1.push( job );
    return job;
}

SiftJob* PopSift::enqueueDevice( int                  w,
                                 int                  h,
                                 const unsigned char* imageData,
                                 size_t               pitchBytes,
                                 cudaEvent_t           inputReadyEvent )
{
    if( _image_mode != ByteImages ) POP_FATAL( "Cannot load byte images into a float pipeline" );
    if( imageData == nullptr ) POP_FATAL( "Null device byte image" );
    AllocTest a = testTextureFit( w, h );
    if( a != AllocTest::Ok ) return nullptr;
    SiftJob* job = new SiftJob( w, h, imageData, pitchBytes, inputReadyEvent );
    _pipe._queue_stage1.push( job );
    return job;
}

SiftJob* PopSift::enqueueDevice( int          w,
                                 int          h,
                                 const float* imageData,
                                 size_t       pitchBytes,
                                 cudaEvent_t   inputReadyEvent )
{
    if( _image_mode != FloatImages ) POP_FATAL( "Cannot load float images into a byte pipeline" );
    if( imageData == nullptr ) POP_FATAL( "Null device float image" );
    AllocTest a = testTextureFit( w, h );
    if( a != AllocTest::Ok ) return nullptr;
    SiftJob* job = new SiftJob( w, h, imageData, pitchBytes, inputReadyEvent );
    _pipe._queue_stage1.push( job );
    return job;
}

void PopSift::uploadImages( )
{
    cudaSetDevice(_device);

    SiftJob* job;
    while( ( job = _pipe._queue_stage1.pull() ) != nullptr ) {
        popsift::ImageBase* img = _pipe._unused.pull();
        try {
            job->waitForInputReady();
            const auto upload_begin = std::chrono::steady_clock::now();
            job->setImg( img );
            const auto upload_end = std::chrono::steady_clock::now();
            job->setUploadMilliseconds(
                std::chrono::duration<double, std::milli>( upload_end - upload_begin ).count() );
            _pipe._queue_stage2.push( job );
        } catch( ... ) {
            _pipe._unused.push( img );
            job->setError( std::current_exception() );
            job->setFeatures( nullptr );
        }
    }
    _pipe._queue_stage2.push( nullptr );
}

void PopSift::extractDownloadLoop( )
{
    cudaSetDevice(_device);
    applyConfiguration(true);

    Pipe& p = _pipe;

    SiftJob* job;
    while( ( job = p._queue_stage2.pull() ) != nullptr ) {
        popsift::ImageBase* img = job->getImg();
        bool image_released = false;
        try {
            applyConfiguration();

            private_init( img->getWidth(), img->getHeight() );

            const auto pyramid_begin = std::chrono::steady_clock::now();
            p._pyramid->step1( _config, img );
            const auto pyramid_end = std::chrono::steady_clock::now();
            p._unused.push( img ); // uploaded input image no longer needed, release for reuse
            image_released = true;

            const auto feature_begin = std::chrono::steady_clock::now();
            p._pyramid->step2( _config );
            const auto feature_end = std::chrono::steady_clock::now();

            const auto download_begin = std::chrono::steady_clock::now();
            popsift::FeaturesHost* features = p._pyramid->get_descriptors( _config );

            const auto download_end = std::chrono::steady_clock::now();
            const auto milliseconds = []( const auto begin, const auto end ) {
                return std::chrono::duration<double, std::milli>( end - begin ).count();
            };
            features->setStageMilliseconds( job->getUploadMilliseconds(),
                                            milliseconds( pyramid_begin, pyramid_end ),
                                            milliseconds( feature_begin, feature_end ),
                                            milliseconds( download_begin, download_end ) );

            bool log_to_file = ( _config.getLogMode() == popsift::Config::All );
            if( log_to_file ) {
                p._pyramid->download_and_save_array( "pyramid" );
                p._pyramid->save_descriptors( _config, features, "pyramid" );
            }

            job->setFeatures( features );
        } catch( ... ) {
            if( !image_released ) {
                if( img != nullptr ) img->completeDeviceLoad( true );
                p._unused.push( img );
            }
            job->setError( std::current_exception() );
            job->setFeatures( nullptr );
        }
    }

    private_uninit();
}

void PopSift::matchPrepareLoop( )
{
    cudaSetDevice(_device);
    applyConfiguration(true);

    Pipe& p = _pipe;

    SiftJob* job;
    while( ( job = p._queue_stage2.pull() ) != nullptr ) {
        popsift::FeaturesDev* features;
        try
        {
            applyConfiguration();

            popsift::ImageBase* img = job->getImg();

            private_init(img->getWidth(), img->getHeight());

            p._pyramid->step1(_config, img);
            p._unused.push(img); // uploaded input image no longer needed, release for reuse

            p._pyramid->step2(_config);

            features = p._pyramid->clone_device_descriptors(_config);
            cudaDeviceSynchronize();
        }
        catch(const std::exception& e)
        {
            job->setError(std::current_exception());
            job->setFeatures(nullptr);
            break;
        }

        job->setFeatures( features );
    }

    private_uninit();
}

SiftJob::SiftJob( int w, int h, const unsigned char* imageData )
    : _w(w)
    , _h(h)
    , _img(nullptr)
    , _pitchBytes(0)
    , _inputReadyEvent(nullptr)
    , _deviceInput(false)
    , _ownsImageData(true)
{
    _f = _p.get_future();

    _imageData = (unsigned char*)malloc( w*h );
    if( _imageData != nullptr )
    {
        memcpy( _imageData, imageData, w*h );
    }
    else
    {
        stringstream ss;
        ss << "Memory limitation" << endl
           << "E    Failed to allocate memory for SiftJob";
        POP_FATAL(ss.str());
    }
}

SiftJob::SiftJob( int w, int h, const float* imageData )
    : _w(w)
    , _h(h)
    , _img(nullptr)
    , _pitchBytes(0)
    , _inputReadyEvent(nullptr)
    , _deviceInput(false)
    , _ownsImageData(true)
{
    _f = _p.get_future();

    _imageData = (unsigned char*)malloc( w*h*sizeof(float) );
    if( _imageData != nullptr )
    {
        memcpy( _imageData, imageData, w*h*sizeof(float) );
    }
    else
    {
        stringstream ss;
        ss << "Memory limitation" << endl
           << "E    Failed to allocate memory for SiftJob";
        POP_FATAL(ss.str());
    }
}

SiftJob::SiftJob( int w, int h, const unsigned char* imageData, size_t pitchBytes,
                  cudaEvent_t inputReadyEvent )
    : _w(w)
    , _h(h)
    , _imageData(const_cast<unsigned char*>(imageData))
    , _img(nullptr)
    , _pitchBytes(pitchBytes)
    , _inputReadyEvent(inputReadyEvent)
    , _deviceInput(true)
    , _ownsImageData(false)
{
    _f = _p.get_future();
}

SiftJob::SiftJob( int w, int h, const float* imageData, size_t pitchBytes,
                  cudaEvent_t inputReadyEvent )
    : _w(w)
    , _h(h)
    , _imageData(const_cast<float*>(imageData))
    , _img(nullptr)
    , _pitchBytes(pitchBytes)
    , _inputReadyEvent(inputReadyEvent)
    , _deviceInput(true)
    , _ownsImageData(false)
{
    _f = _p.get_future();
}

SiftJob::~SiftJob( )
{
    if( _ownsImageData ) free( _imageData );
}

void SiftJob::setImg( popsift::ImageBase* img )
{
    waitForInputReady();
    img->resetDimensions( _w, _h );
    if( _deviceInput ) img->loadDevice( _imageData, _pitchBytes );
    else img->load( _imageData );
    _img = img;
}

void SiftJob::waitForInputReady()
{
    if( _inputReadyEvent != nullptr ) {
        cudaError_t err = cudaEventSynchronize( _inputReadyEvent );
        POP_CUDA_FATAL_TEST( err, "Device input preparation failed: " );
        _inputReadyEvent = nullptr;
    }
}

popsift::ImageBase* SiftJob::getImg()
{
    return _img;
}

void SiftJob::setFeatures( popsift::FeaturesBase* f )
{
    _p.set_value( f );
}

void SiftJob::setUploadMilliseconds( double milliseconds )
{
    _uploadMilliseconds = milliseconds;
}

double SiftJob::getUploadMilliseconds() const
{
    return _uploadMilliseconds;
}

popsift::FeaturesHost* SiftJob::get()
{
    return getHost();
}

popsift::FeaturesBase* SiftJob::getBase()
{
    return _f.get();
}

popsift::FeaturesHost* SiftJob::getHost()
{
    popsift::FeaturesBase* features = _f.get();
    if( _err != nullptr ) {
        std::rethrow_exception( _err );
    }
    return dynamic_cast<popsift::FeaturesHost*>( features );
}

popsift::FeaturesDev* SiftJob::getDev()
{
    popsift::FeaturesBase* features = _f.get();
    if(this->_err != nullptr) {
        std::rethrow_exception(this->_err);
    }
    return dynamic_cast<popsift::FeaturesDev*>(features);
}

void SiftJob::setError(std::exception_ptr ptr)
{
    this->_err = ptr;
}

void PopSift::Pipe::uninit()
{
    _queue_stage1.push( nullptr );
    if(_thread_stage2 != nullptr)
    {
        _thread_stage2->join();
        _thread_stage2.reset(nullptr);
    }
    if(_thread_stage1 != nullptr)
    {
        _thread_stage1->join();
        _thread_stage1.reset(nullptr);
    }

    while( !_unused.empty() )
    {
        popsift::ImageBase* img = _unused.pull();
        delete img;
    }
}
