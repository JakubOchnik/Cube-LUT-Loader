#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <FileIOMock.hpp>
#include <CubeLUTMock.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>

using namespace ::testing;

class FileIOTest : public ::testing::Test {
protected:
    int defaultWidth = 2;
    int defaultHeight = 2;
    cv::Mat testMat = cv::Mat(defaultWidth, defaultHeight, CV_8UC3);

    cv::Mat getInitializedMatWithAlpha() {
        std::vector<cv::Mat1b> channels;
        channels.reserve(4);
        channels.emplace_back(defaultWidth, defaultHeight, 0); // b
        channels.emplace_back(defaultWidth, defaultHeight, 1); // g
        channels.emplace_back(defaultWidth, defaultHeight, 2); // r
        channels.emplace_back(defaultWidth, defaultHeight, 3); // a
        cv::Mat dstMat;
        cv::merge(channels, dstMat);
        return dstMat;
    }

    InputParams params;
};

TEST_F(FileIOTest, testLoadImage) {
    FileIOMock loader(InputParams{});

    EXPECT_CALL(loader, readImage).WillOnce(Return(testMat));
    EXPECT_TRUE(loader.loadImg());
    EXPECT_TRUE(loader.getAlpha().empty());
}

namespace {
    void compareChannel(cv::Mat mat, int channelNumber, const std::vector<uchar>& values) {
        cv::Mat1b channel;
        cv::extractChannel(mat, channel, channelNumber);
        ASSERT_EQ(channel.rows * channel.cols, values.size());
        const auto* matData = channel.data;
        for (int i{}; i < values.size(); ++i) {
            EXPECT_EQ(values[i], matData[i]);
        }
    }
}

TEST_F(FileIOTest, loadImageWithAlpha) {
    FileIOMock loader(InputParams{});

    const auto exampleAlphaMat = getInitializedMatWithAlpha();
    EXPECT_CALL(loader, readImage).WillOnce(Return(exampleAlphaMat));
    ASSERT_TRUE(loader.loadImg());

    const auto& alphaChannel = loader.getAlpha();
    EXPECT_FALSE(alphaChannel.empty());
    compareChannel(alphaChannel, 0, { 3, 3, 3, 3 });

    const auto& img = loader.getImg();
    EXPECT_EQ(img.channels(), 3);
    compareChannel(img, 0, { 0, 0, 0, 0 });
    compareChannel(img, 1, { 1, 1, 1, 1 });
    compareChannel(img, 2, { 2, 2, 2, 2 });
}

TEST_F(FileIOTest, writeImageWithAlpha) {
    FileIOMock loader(InputParams{});

    const auto exampleAlphaMat = getInitializedMatWithAlpha();
    EXPECT_CALL(loader, readImage).WillOnce(Return(exampleAlphaMat));
    ASSERT_TRUE(loader.loadImg());

    const auto& alphaChannel = loader.getAlpha();
    EXPECT_FALSE(alphaChannel.empty());
    compareChannel(alphaChannel, 0, { 3, 3, 3, 3 });

    const auto& img = loader.getImg();
    EXPECT_EQ(img.channels(), 3);
    compareChannel(img, 0, { 0, 0, 0, 0 });
    compareChannel(img, 1, { 1, 1, 1, 1 });
    compareChannel(img, 2, { 2, 2, 2, 2 });
}

TEST_F(FileIOTest, testLoadImageIncorrectPath) {
    FileIOMock loader(InputParams{});

    EXPECT_CALL(loader, readImage).WillOnce(Return(cv::Mat()));
    EXPECT_FALSE(loader.loadImg());
}

TEST_F(FileIOTest, testLoadLutIncorrectPath) {
    FileIOMock loader(params);
    std::unique_ptr<BasicCubeLUTMock> lutMock = std::make_unique<BasicCubeLUTMock>();
    EXPECT_CALL(*lutMock, loadCubeFile).Times(0);
    loader.setCube(std::move(lutMock));
    EXPECT_FALSE(loader.loadLut());
}

TEST_F(FileIOTest, testLoadLut) {
    constexpr auto lutPath = "resources/alog.cube";
    params.setInputLutPath(lutPath);
    FileIOMock loader(params);
    std::unique_ptr<BasicCubeLUTMock> lutMock = std::make_unique<BasicCubeLUTMock>();
    EXPECT_CALL(*lutMock, loadCubeFile).Times(1);
    loader.setCube(std::move(lutMock));
    EXPECT_TRUE(loader.loadLut());
}

TEST_F(FileIOTest, testLoadLutFailed) {
    constexpr auto lutPath = "resources/alog.cube";
    params.setInputLutPath(lutPath);
    FileIOMock loader(params);
    std::unique_ptr<BasicCubeLUTMock> lutMock = std::make_unique<BasicCubeLUTMock>();
    EXPECT_CALL(*lutMock, loadCubeFile).WillOnce(Throw(std::runtime_error("TEST")));
    loader.setCube(std::move(lutMock));
    EXPECT_FALSE(loader.loadLut());
}


TEST_F(FileIOTest, saveWithForceOverwrite) {
    params.setForceOverwrite(true);
    FileIOMock loader(params);
    EXPECT_CALL(loader, fileExists).Times(0);
    EXPECT_CALL(loader, writeImage).WillOnce(Return(true));
    EXPECT_TRUE(loader.saveImg({}));

    EXPECT_CALL(loader, fileExists).Times(0);
    EXPECT_CALL(loader, writeImage).WillOnce(Return(false));
    EXPECT_FALSE(loader.saveImg({}));
}

TEST_F(FileIOTest, saveWithoutForceOverwrite) {
    params.setForceOverwrite(false);
    FileIOMock loader(params);
    EXPECT_CALL(loader, fileExists).WillOnce(Invoke([](std::error_code& ec){
        return true;
    }));
    EXPECT_CALL(loader, writeImage).Times(0);
    EXPECT_FALSE(loader.saveImg({}));

    EXPECT_CALL(loader, fileExists).WillOnce(Invoke([](std::error_code& ec){
        ec = std::make_error_code(std::errc::read_only_file_system);
        return false;
    }));
    EXPECT_CALL(loader, writeImage).Times(0);
    EXPECT_FALSE(loader.saveImg({}));

    EXPECT_CALL(loader, fileExists).WillOnce(Return(false));
    EXPECT_CALL(loader, writeImage).WillOnce(Return(true));
    EXPECT_TRUE(loader.saveImg({}));
}

TEST_F(FileIOTest, readHighBitDepth) {
    FileIOMock loader(params);
    cv::Mat mat16(cv::Size(10, 10), CV_16UC3);
    EXPECT_CALL(loader, readImage).WillOnce(Return(mat16));
    EXPECT_TRUE(loader.loadImg());
    const auto parsedMat16 = loader.getImg();
    EXPECT_EQ(parsedMat16.depth(), CV_8U);
    EXPECT_EQ(parsedMat16.channels(), 3);
    EXPECT_EQ(parsedMat16.type(), CV_8UC3);

    cv::Mat mat16alpha(cv::Size(10, 10), CV_16UC4);
    EXPECT_CALL(loader, readImage).WillOnce(Return(mat16alpha));
    EXPECT_TRUE(loader.loadImg());
    const auto parsedMat16alpha = loader.getImg();
    EXPECT_EQ(parsedMat16alpha.depth(), CV_8U);
    EXPECT_EQ(parsedMat16alpha.channels(), 3);
    EXPECT_EQ(parsedMat16alpha.type(), CV_8UC3);
    EXPECT_FALSE(loader.getAlpha().empty());
}

// ---------------------------------------------------------------------------------------------------------------------
// High bit depth input images (GH-81)
//
// Since GH-60 (alpha channel support) images are read with cv::IMREAD_UNCHANGED, so a 16-bit TIFF/PNG reaches FileIO
// with its native depth. The processing pipeline only supports 8-bit images, so FileIO must convert them.
//
// 1. Original issue (fixed in 68911d4): 16-bit images (e.g. a 16-bit RGBA TIFF exported from an editor) were passed
//    as-is to the 8-bit pipeline and could not be loaded/processed.
// 2. Regression introduced by that fix: the conversion used cv::normalize(NORM_MINMAX), i.e. it stretched every
//    image to its own min/max (computed across all channels, alpha included) instead of mapping the 16-bit range
//    [0, 65535] to [0, 255]. Any image not spanning the full range came out with different brightness/contrast than
//    with cv::imread's own 8-bit conversion (the behaviour before GH-60).
// ---------------------------------------------------------------------------------------------------------------------
namespace {
    // Same mapping as cv::imread uses when converting a 16-bit image to 8 bits
    uchar expected8bit(ushort value16) {
        return cv::saturate_cast<uchar>(value16 * 255.0 / 65535.0);
    }

    // 1x2 BGR image: first pixel = first, second pixel = second
    cv::Mat make16bitBGR(const cv::Vec3w& first, const cv::Vec3w& second) {
        cv::Mat_<cv::Vec3w> mat(1, 2);
        mat(0, 0) = first;
        mat(0, 1) = second;
        return mat;
    }

    // 1x2 BGRA image with the same alpha for both pixels
    cv::Mat make16bitBGRA(const cv::Vec3w& first, const cv::Vec3w& second, ushort alpha) {
        cv::Mat_<cv::Vec4w> mat(1, 2);
        mat(0, 0) = {first[0], first[1], first[2], alpha};
        mat(0, 1) = {second[0], second[1], second[2], alpha};
        return mat;
    }

    void expectPixels8bit(const cv::Mat3b& img, const cv::Vec3w& first16, const cv::Vec3w& second16) {
        ASSERT_EQ(img.type(), CV_8UC3);
        ASSERT_EQ(img.size(), cv::Size(2, 1));
        for (int c = 0; c < 3; ++c) {
            EXPECT_EQ(img(0, 0)[c], expected8bit(first16[c])) << "pixel 0, channel " << c;
            EXPECT_EQ(img(0, 1)[c], expected8bit(second16[c])) << "pixel 1, channel " << c;
        }
    }
}

// Original issue (68911d4): a 16-bit RGB image must load and be converted to 8-bit with correctly scaled values
TEST_F(FileIOTest, load16bitRgbImageConvertsTo8bit) {
    FileIOMock loader(params);
    const cv::Vec3w first{0, 32896, 65535};
    const cv::Vec3w second{65535, 0, 32896};
    EXPECT_CALL(loader, readImage).WillOnce(Return(make16bitBGR(first, second)));

    ASSERT_TRUE(loader.loadImg());
    expectPixels8bit(loader.getImg(), first, second);
    EXPECT_TRUE(loader.getAlpha().empty());
}

// Original issue (68911d4): a 16-bit RGBA image must load, color and alpha both converted to 8-bit
TEST_F(FileIOTest, load16bitRgbaImageConvertsColorAndAlphaTo8bit) {
    FileIOMock loader(params);
    const cv::Vec3w first{0, 32896, 65535};
    const cv::Vec3w second{65535, 0, 32896};
    constexpr ushort alpha = 32896;
    EXPECT_CALL(loader, readImage).WillOnce(Return(make16bitBGRA(first, second, alpha)));

    ASSERT_TRUE(loader.loadImg());
    expectPixels8bit(loader.getImg(), first, second);

    const auto& alphaChannel = loader.getAlpha();
    ASSERT_EQ(alphaChannel.type(), CV_8UC1);
    compareChannel(alphaChannel, 0, {expected8bit(alpha), expected8bit(alpha)});
}

// Original issue (68911d4), end to end with the real cv::imread/cv::imwrite: a 16-bit RGBA TIFF on disk (the kind of
// file that triggered the bug) must load, and saving it must give back an 8-bit image with the alpha channel restored.
TEST_F(FileIOTest, load16bitRgbaTiffFromDiskAndSave) {
    const auto tmpDir = std::filesystem::temp_directory_path();
    const auto inputPath = (tmpDir / "lut_loader_test_16bit_rgba_in.tiff").string();
    const auto outputPath = (tmpDir / "lut_loader_test_16bit_rgba_out.tiff").string();
    const cv::Vec3w first{1000, 20000, 60000};
    const cv::Vec3w second{65535, 0, 32896};
    constexpr ushort alpha = 65535;
    ASSERT_TRUE(cv::imwrite(inputPath, make16bitBGRA(first, second, alpha)));

    InputParams diskParams{ProcessingMode::CPU, 1, InterpolationMethod::Trilinear, inputPath, outputPath,
                           true, "", 100.0f, 0, 0};
    FileIO fileIO(diskParams);
    ASSERT_TRUE(fileIO.loadImg());
    expectPixels8bit(fileIO.getImg(), first, second);
    ASSERT_FALSE(fileIO.getAlpha().empty());

    ASSERT_TRUE(fileIO.saveImg(fileIO.getImg()));
    const auto saved = cv::imread(outputPath, cv::IMREAD_UNCHANGED);
    EXPECT_EQ(saved.type(), CV_8UC4);
    compareChannel(saved, 3, {expected8bit(alpha), expected8bit(alpha)});

    std::filesystem::remove(inputPath);
    std::filesystem::remove(outputPath);
}

// Regression: a 16-bit image that doesn't span the full [0, 65535] range must NOT be contrast-stretched.
// With NORM_MINMAX, 8000 -> 0 and 40000 -> 255 (instead of 31 and 156).
TEST_F(FileIOTest, load16bitImageDoesNotStretchContrast) {
    FileIOMock loader(params);
    const cv::Vec3w dark{8000, 8000, 8000};
    const cv::Vec3w bright{40000, 40000, 40000};
    EXPECT_CALL(loader, readImage).WillOnce(Return(make16bitBGR(dark, bright)));

    ASSERT_TRUE(loader.loadImg());
    expectPixels8bit(loader.getImg(), dark, bright);
}

// Regression: a uniform 16-bit image must keep its value. With NORM_MINMAX (min == max) it became fully black.
TEST_F(FileIOTest, loadUniform16bitImageKeepsItsValue) {
    FileIOMock loader(params);
    const cv::Vec3w gray{32896, 32896, 32896};
    EXPECT_CALL(loader, readImage).WillOnce(Return(make16bitBGR(gray, gray)));

    ASSERT_TRUE(loader.loadImg());
    expectPixels8bit(loader.getImg(), gray, gray);
}

// Regression: the alpha channel must not influence the converted colors. With NORM_MINMAX the min/max were computed
// across all 4 channels, so the same RGB values gave different results depending on the alpha value.
TEST_F(FileIOTest, load16bitRgbaColorIsIndependentOfAlpha) {
    const cv::Vec3w first{30000, 35000, 40000};
    const cv::Vec3w second{31000, 36000, 39000};

    for (const ushort alpha : {ushort{0}, ushort{20000}, ushort{65535}}) {
        SCOPED_TRACE(::testing::Message() << "alpha = " << alpha);
        FileIOMock loader(params);
        EXPECT_CALL(loader, readImage).WillOnce(Return(make16bitBGRA(first, second, alpha)));
        ASSERT_TRUE(loader.loadImg());
        expectPixels8bit(loader.getImg(), first, second);
        compareChannel(loader.getAlpha(), 0, {expected8bit(alpha), expected8bit(alpha)});
    }
}

// Floating point images are expected in the [0, 1] range and must be mapped to [0, 255] (not min/max stretched)
TEST_F(FileIOTest, loadFloatImageConvertsTo8bit) {
    FileIOMock loader(params);
    cv::Mat_<cv::Vec3f> mat(1, 2);
    mat(0, 0) = {0.25f, 0.25f, 0.25f};
    mat(0, 1) = {0.5f, 0.5f, 0.5f};
    EXPECT_CALL(loader, readImage).WillOnce(Return(cv::Mat(mat)));

    ASSERT_TRUE(loader.loadImg());
    const auto& img = loader.getImg();
    ASSERT_EQ(img.type(), CV_8UC3);
    for (int c = 0; c < 3; ++c) {
        EXPECT_EQ(img(0, 0)[c], 64);
        EXPECT_EQ(img(0, 1)[c], 128);
    }
}
