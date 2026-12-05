/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * =============================================================================
 */

import {browser, cast, env, expandDims, image, reshape, tensor1d, Tensor1D, tensor2d, Tensor2D, Tensor3D, Tensor4D, tidy, util} from '@tensorflow/tfjs-core';
import {WebcamConfig} from '../types';
import {LazyIterator} from './lazy_iterator';

/**
 * Provide a stream of image tensors from webcam video stream. Only works in
 * browser environment.
 */
export class WebcamIterator extends LazyIterator<Tensor3D> {
  private isClosed = true;
  private stream: MediaStream;
  private resize = false;
  private cropSize: [number, number];
  private cropBox: Tensor2D;
  private cropBoxInd: Tensor1D;

  private constructor(
      protected readonly webcamVideoElement: HTMLVideoElement,
      protected readonly webcamConfig: WebcamConfig) {
    super();
    if (!(this.needToResize())) return;
    {
      this.resize = true;
      // CG305: Resize metadata originates in optional caller configuration and is used only after the existing resize predicate.
      //@cg-expect-error
      this.cropSize =
          // CG305: The existing resize predicate establishes the supplied width and height; retain their configuration values.
          //@cg-expect-error
          [this.webcamConfig.resizeHeight, this.webcamConfig.resizeWidth];
      this.cropBoxInd = tensor1d([0], 'int32');
      // CG305: An omitted centre-crop flag selects the full frame.
      //@cg-expect-error
      if (this.webcamConfig.centerCrop) {
        // Calculate the box based on resizing shape.
        const widthCroppingRatio =
            // CG305: The resize width is supplied through optional configuration and is used after the resize predicate.
            //@cg-expect-error
            this.webcamConfig.resizeWidth * 1.0 / this.webcamVideoElement.width;
        // CG305: The resize height is supplied through optional configuration and is used after the resize predicate.
        //@cg-expect-error
        const heightCroppingRatio = this.webcamConfig.resizeHeight * 1.0 /
            this.webcamVideoElement.height;
        const widthCropStart = (1 - widthCroppingRatio) / 2;
        const heightCropStart = (1 - heightCroppingRatio) / 2;
        const widthCropEnd = widthCropStart + widthCroppingRatio;
        const heightCropEnd = heightCroppingRatio + heightCropStart;
        this.cropBox = tensor2d(
            [heightCropStart, widthCropStart, heightCropEnd, widthCropEnd],
            [1, 4]);
      } else {
        this.cropBox = tensor2d([0, 0, 1, 1], [1, 4]);
      }
    }
  }

  summary() {
    return `webcam`;
  }

  // Construct a WebcamIterator and start it's video stream.
  static async create(
      // CG305: The webcam factory can create its own video element when callers omit it.
      //@cg-expect-error
      webcamVideoElement?: HTMLVideoElement, webcamConfig: WebcamConfig = {}) {
    if (!env().get('IS_BROWSER')) {
      throw new Error(
          'tf.data.webcam is only supported in browser environment.');
    }

    const video = webcamVideoElement ?? createHiddenWebcamVideo(webcamConfig);
    const webcamIterator = new WebcamIterator(video, webcamConfig);
    await webcamIterator.start();
    return webcamIterator;
  }

  // Async function to start video stream.
  async start(): Promise<void> {
    this.stream = await requestWebcamStream(this.webcamConfig, this.webcamVideoElement);
    // Stream attachment can fail before playback starts, so both operations
    // must be covered by the same cleanup boundary.
    try {
      this.attachStream();
      await this.webcamVideoElement.play();
      await waitForWebcamMetadata(this.webcamVideoElement);
      this.isClosed = false;
    } catch (error) {
      this.stop();
      // CG305: Re-throw the original arbitrary JavaScript rejection after stopping the stream.
      //@cg-expect-error
      throw error;
    }
  }

  private attachStream(): void {
    // Older browsers may not support assigning a MediaStream to srcObject.
    try {
      this.webcamVideoElement.srcObject = this.stream;
    } catch (error) {
      // CG305: The compatibility fallback logs the original arbitrary thrown value.
      //@cg-expect-error
      console.log(error);
      this.webcamVideoElement.src = window.URL.createObjectURL(
          // CG305: The legacy createObjectURL fallback intentionally bridges historical MediaStream browser APIs and current DOM typings.
          //@cg-expect-error
          this.stream as unknown as MediaSource);
    }
  }

  async next(): Promise<{value: Tensor3D, done: false}|{value: null, done: true}> {
    if (this.isClosed) {
      return {value: null, done: true};
    }

    let img: Tensor3D;
    try {
      img = browser.fromPixels(this.webcamVideoElement);
    } catch (e) {
      throw new Error(
          // CG305: Pixel-conversion failures can throw arbitrary JavaScript values and are serialized for diagnostics.
          //@cg-expect-error
          `Error thrown converting video to pixels: ${JSON.stringify(e)}`);
    }
    if (this.resize) {
      try {
        return {value: this.cropAndResizeFrame(img), done: false};
      } catch (e) {
        // CG305: The existing crop error diagnostic reads the thrown value's message; preserve the original behaviour for non-Error values.
        //@cg-expect-error
        throw new Error(`Error thrown cropping the video: ${e.message}`);
      } finally {
        img.dispose();
      }
    } else {
      return {value: img, done: false};
    }
  }

  private needToResize() {
    // If resizeWidth and resizeHeight are provided, and different from the
    // width and height of original HTMLVideoElement, then resizing and cropping
    // is required.
    const {resizeWidth = 0, resizeHeight = 0} = this.webcamConfig;
    if (resizeWidth && resizeHeight &&
        (this.webcamVideoElement.width !== resizeWidth ||
         this.webcamVideoElement.height !== resizeHeight)) {
      return true;
    }
    return false;
  }

  // Cropping and resizing each frame based on config
  cropAndResizeFrame(img: Tensor3D): Tensor3D {
    return tidy(() => {
      const expandedImage: Tensor4D = expandDims(cast(img, 'float32'), (0));
      const resizedImage = image.cropAndResize(
          expandedImage, this.cropBox, this.cropBoxInd, this.cropSize,
          'bilinear');
      // Extract image from batch cropping.
      const shape = resizedImage.shape;
      return reshape(resizedImage, shape.slice(1) as [number, number, number]);
    });
  }

  // Capture one frame from the video stream, and extract the value from
  // iterator.next() result.
  async capture(): Promise<Tensor3D> {
    return (await this.next()).value;
  }

  // Stop the video stream and pause webcam iterator.
  stop(): void {
    const tracks = this.stream.getTracks();

    tracks.forEach(track => track.stop());

    try {
      this.webcamVideoElement.srcObject = null;
    } catch (error) {
      // CG305: The fallback logs the original arbitrary thrown value.
      //@cg-expect-error
      console.log(error);
      this.webcamVideoElement.src = null;
    }
    this.isClosed = true;
  }

  // Override toArray() function to prevent collecting.
  override toArray(): Promise<Tensor3D[]> {
    throw new Error('Can not convert infinite video stream to array.');
  }
}

/** Create the implicit video element only when both dimensions are supplied. */
function createHiddenWebcamVideo(config: WebcamConfig): HTMLVideoElement {
  const video = document.createElement('video');
  const {resizeWidth = 0, resizeHeight = 0} = config;
  if (!resizeWidth || !resizeHeight) {
    throw new Error(
        'Please provide webcam video element, or resizeWidth and ' +
        'resizeHeight to create a hidden video element.');
  }
  video.width = resizeWidth;
  video.height = resizeHeight;
  return video;
}

/** A missing facing mode defaults to the front camera, as in the webcam API. */
async function requestWebcamStream(config: WebcamConfig, video: HTMLVideoElement):
    Promise<MediaStream> {
  const {facingMode: requestedFacingMode = 'user'} = config;
  const facingMode = requestedFacingMode || 'user';
  util.assert(facingMode === 'user' || facingMode === 'environment',
      // CG305: Invalid facing-mode diagnostics preserve the originally supplied optional configuration.
      //@cg-expect-error
      () => `Invalid webcam facing mode: ${config.facingMode}. Please provide 'user' or 'environment'`);
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      // CG305: Device selection is optional and omission leaves selection to the browser.
      //@cg-expect-error
      video: {deviceId: config.deviceId, facingMode, width: video.width, height: video.height}
    });
  } catch (error) {
    // Preserve the original error and stack for permission or device failures.
    if (error instanceof Error) {
      error.message = `Error thrown while initializing video stream: ${error.message}`;
    }
    // CG305: The original arbitrary thrown value is re-thrown to preserve rejection identity.
    //@cg-expect-error
    throw error;
  }
  if (!stream) {
    throw new Error('Could not obtain video from webcam.');
  }
  return stream;
}

/** Some browsers resolve play() before metadata becomes available. */
async function waitForWebcamMetadata(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= 1) {
    return;
  }
  await new Promise<void>(resolve => {
    video.addEventListener('loadedmetadata', () => resolve(), {once: true});
  });
}
