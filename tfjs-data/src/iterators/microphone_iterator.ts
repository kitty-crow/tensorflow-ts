/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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

import {env, Rank, ShapeMap, Tensor, tensor, Tensor2D, Tensor3D, util} from '@tensorflow/tfjs-core';
import {MicrophoneConfig} from '../types';
import {LazyIterator} from './lazy_iterator';

/** Audio tensors enabled by the microphone configuration. */
export type MicrophoneFrame = {
  // CG305: A waveform-only microphone frame intentionally has no spectrogram tensor.
  //@cg-expect-error
  spectrogram: Tensor3D|undefined;
  // CG305: A spectrogram-only microphone frame intentionally has no waveform tensor.
  //@cg-expect-error
  waveform: Tensor2D|undefined;
};

/** Default to the device rate when no truthy rate was supplied. */
export function resolveMicrophoneSampleRate(
    // CG305: An omitted sampling rate selects the device sampling rate.
    //@cg-expect-error
    requested: number|undefined, available: number): number {
  if (!requested) {
    return available;
  }
  if (requested !== available) {
    throw new Error(
        `Mismatch in sampling rate: ` +
        `Expected: ${requested}; ` +
        `Actual: ${available}`);
  }
  return requested;
}

/**
 * Provide a stream of tensors from microphone audio stream. The tensors are
 * representing audio data as frequency-domain spectrogram generated with
 * browser's native FFT. Tensors representing time-domain waveform is available
 * based on configuration. Only works in browser environment.
 */
export class MicrophoneIterator extends LazyIterator<MicrophoneFrame> {
  private isClosed = false;
  private stream: MediaStream;
  private readonly fftSize: number;
  private readonly columnTruncateLength: number;
  private freqData: Float32Array;
  private timeData: Float32Array;
  private readonly numFrames: number;
  private analyser: AnalyserNode;
  private audioContext: AudioContext;
  private sampleRateHz: number;
  private readonly audioTrackConstraints: MediaTrackConstraints;
  private readonly smoothingTimeConstant: number;
  private readonly includeSpectrogram: boolean;
  private readonly includeWaveform: boolean;

  private constructor(protected readonly microphoneConfig: MicrophoneConfig) {
    super();
    const {fftSize = 1024} = microphoneConfig;
    this.fftSize = fftSize || 1024;
    const fftSizeLog2 = Math.log2(this.fftSize);
    if (this.fftSize < 0 || fftSizeLog2 < 4 || fftSizeLog2 > 14 ||
        !Number.isInteger(fftSizeLog2)) {
      throw new Error(
          `Invalid fftSize: it must be a power of 2 between ` +
          `2 to 4 and 2 to 14, but got ${this.fftSize}`);
    }

    const {numFramesPerSpectrogram = 43, columnTruncateLength = this.fftSize,
      smoothingTimeConstant = 0, includeSpectrogram = true,
      includeWaveform = false} = microphoneConfig;
    this.numFrames = numFramesPerSpectrogram || 43;
    // CG305: Microphone configuration can omit a requested sampling rate.
    //@cg-expect-error
    this.sampleRateHz = microphoneConfig.sampleRateHz;
    this.columnTruncateLength = columnTruncateLength || this.fftSize;
    // CG305: Microphone configuration can omit browser audio-track constraints.
    //@cg-expect-error
    this.audioTrackConstraints = microphoneConfig.audioTrackConstraints;
    this.smoothingTimeConstant = smoothingTimeConstant || 0;

    this.includeSpectrogram =
        includeSpectrogram !== false;
    this.includeWaveform =
        includeWaveform === true;
    if (!this.includeSpectrogram && !this.includeWaveform) {
      throw new Error(
          'Both includeSpectrogram and includeWaveform are false. ' +
          'At least one type of data should be returned.');
    }
  }

  summary() {
    return `microphone`;
  }

  // Construct a MicrophoneIterator and start the audio stream.
  static async create(microphoneConfig: MicrophoneConfig = {}) {
    if (!env().get('IS_BROWSER')) {
      throw new Error(
          'microphone API is only supported in browser environment.');
    }

    const microphoneIterator = new MicrophoneIterator(microphoneConfig);

    // Call async function start() to initialize the audio stream.
    await microphoneIterator.start();

    return microphoneIterator;
  }

  // Start the audio stream and FFT.
  async start(): Promise<void> {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: this.audioTrackConstraints == null ? true :
                                                    this.audioTrackConstraints,
        video: false
      });
    } catch (e) {
      throw new Error(
          // CG305: The browser may reject with arbitrary values; retain the legacy message property access, including its null failure.
          //@cg-expect-error
          `Error thrown while initializing video stream: ${e.message}`);
    }

    if (!this.stream) {
      throw new Error('Could not obtain audio from microphone.');
    }

    const audioWindow: typeof window & {
      // CG305: Legacy WebKit exposes an optional prefixed audio context constructor.
      //@cg-expect-error
      webkitAudioContext?: typeof AudioContext
    } = window;
    const ctxConstructor =
        // CG305: Audio context detection falls back to the optional WebKit constructor.
        //@cg-expect-error
        audioWindow.AudioContext || audioWindow.webkitAudioContext;
    this.audioContext = new ctxConstructor();

    this.sampleRateHz = resolveMicrophoneSampleRate(
        this.sampleRateHz, this.audioContext.sampleRate);

    const streamSource = this.audioContext.createMediaStreamSource(this.stream);
    this.analyser = this.audioContext.createAnalyser();
    this.analyser.fftSize = this.fftSize * 2;
    this.analyser.smoothingTimeConstant = this.smoothingTimeConstant;
    streamSource.connect(this.analyser);
    this.freqData = new Float32Array(this.fftSize);
    this.timeData = new Float32Array(this.fftSize);
    this.isClosed = false;
    return;
  }

  async next(): Promise<{value: MicrophoneFrame, done: false}|{value: null, done: true}> {
    if (this.isClosed) {
      return {value: null, done: true};
    }

    // CG305: The spectrogram tensor is absent when spectrogram output is disabled.
    //@cg-expect-error
    let spectrogramTensor: Tensor3D|undefined;
    // CG305: The waveform tensor is absent when waveform output is disabled.
    //@cg-expect-error
    let waveformTensor: Tensor2D|undefined;

    const audioDataQueue = await this.getAudioData();
    if (this.includeSpectrogram) {
      const freqData = this.flattenQueue(audioDataQueue.freqDataQueue);
      spectrogramTensor = this.getTensorFromAudioDataArray<Rank.R3>(
          freqData, [this.numFrames, this.columnTruncateLength, 1]);
    }
    if (this.includeWaveform) {
      const timeData = this.flattenQueue(audioDataQueue.timeDataQueue);
      waveformTensor = this.getTensorFromAudioDataArray<Rank.R2>(
          timeData, [this.numFrames * this.fftSize, 1]);
    }

    return {
      // CG305: Frames retain both output keys, including an absent disabled output.
      //@cg-expect-error
      value: {'spectrogram': spectrogramTensor, 'waveform': waveformTensor},
      done: false
    };
  }

  // Capture one result from the audio stream, and extract the value from
  // iterator.next() result.
  async capture(): Promise<MicrophoneFrame|null> {
    return (await this.next()).value;
  }

  private async getAudioData():
      Promise<{freqDataQueue: Float32Array[], timeDataQueue: Float32Array[]}> {
    const freqDataQueue: Float32Array[] = [];
    const timeDataQueue: Float32Array[] = [];
    let currentFrames = 0;
    return new Promise(resolve => {
      const intervalID = setInterval(() => {
        if (this.includeSpectrogram) {
          this.collectFrequencyFrame(freqDataQueue, () => {
            resolve({freqDataQueue, timeDataQueue});
          });
        }
        if (this.includeWaveform) {
          this.analyser.getFloatTimeDomainData(this.timeData);
          timeDataQueue.push(this.timeData.slice());
        }

        // Clean interval and return when all frames have been collected
        if (++currentFrames === this.numFrames) {
          clearInterval(intervalID);
          resolve({freqDataQueue, timeDataQueue});
        }
      }, this.fftSize / this.sampleRateHz * 1e3);
    });
  }

  /** Keep the initialisation notification before adding the captured frame. */
  private collectFrequencyFrame(
      queue: Float32Array[], onInitialising: () => void): void {
    this.analyser.getFloatFrequencyData(this.freqData);
    if ((this.freqData[0] ?? 0) === -Infinity) {
      onInitialising();
    }
    queue.push(this.freqData.slice(0, this.columnTruncateLength));
  }

  // Stop the audio stream and pause the iterator.
  stop(): void {
    if (!(!this.isClosed)) return;
    {
      this.isClosed = true;
      this.analyser.disconnect();
      // stop() is synchronous; report failure of asynchronous audio teardown.
      // CG305: Audio context close may reject with an arbitrary JavaScript value.
      //@cg-expect-error
      this.audioContext.close().catch((error: unknown) => {
        console.error('Could not close microphone audio context:', error);
      });
      if (this.stream != null && this.stream.getTracks().length > 0) {
        // CG305: Preserve the second track-list read and original failure if it no longer contains the first track.
        //@cg-expect-error
        this.stream.getTracks()[0].stop();
      }
    }
  }

  // Override toArray() function to prevent collecting.
  override toArray(): Promise<MicrophoneFrame[]> {
    throw new Error('Can not convert infinite audio stream to array.');
  }

  // Return audio sampling rate in Hz
  getSampleRate(): number {
    return this.sampleRateHz;
  }

  private flattenQueue(queue: Float32Array[]): Float32Array {
    // CG305: The existing queue contract throws on an empty or sparse first frame; preserve native access and error timing.
    //@cg-expect-error
    const frameSize = queue[0].length;
    const freqData = new Float32Array(queue.length * frameSize);
    queue.forEach((data, i) => freqData.set(data, i * frameSize));
    return freqData;
  }

  private getTensorFromAudioDataArray<R extends Rank>(
      freqData: Float32Array, shape: ShapeMap[R]): Tensor<R> {
    const vals = new Float32Array(util.sizeFromShape(shape));
    // If the data is less than the output shape, the rest is padded with zeros.
    vals.set(freqData, vals.length - freqData.length);
    return tensor<R>(vals, shape);
  }
}
