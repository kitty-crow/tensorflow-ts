/**
 * @license
 * Copyright 2017 Google LLC. All Rights Reserved.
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
 * =============================================================================
 */

import {isMobile, mockIsMobile} from './device_util';

describe('mobile detection mock state', () => {
  // CG305: The test explicitly clears the override rather than assigning false.
  //@cg-expect-error
  afterEach(() => mockIsMobile(undefined));

  it('distinguishes a false override from a cleared override', () => {
    const detected = isMobile();
    mockIsMobile(false);
    expect(isMobile()).toBe(false);
    mockIsMobile(true);
    expect(isMobile()).toBe(true);
    // CG305: An explicit undefined argument clears the override and restores device detection.
    //@cg-expect-error
    mockIsMobile(undefined);
    expect(isMobile()).toBe(detected);
  });
});

describe('mobile navigator detection', () => {
  it('uses a mobile hint when the user agent and vendor are empty', () => {
    const nav = {product: '', userAgent: '', vendor: ''};
    expect(isMobile({...nav, userAgentData: {mobile: true}})).toBeTrue();
    expect(isMobile({...nav, userAgentData: {mobile: false}})).toBeFalse();
    expect(isMobile(nav)).toBeFalse();
  });
  it('uses the vendor before the mobile hint when the user agent is empty', () => {
    expect(isMobile({product: '', userAgent: '', vendor: 'Android mobile',
      userAgentData: {mobile: false}})).toBeTrue();
    expect(isMobile({product: '', userAgent: '', vendor: 'Desktop',
      userAgentData: {mobile: true}})).toBeFalse();
  });
  it('preserves user agent precedence and React Native detection', () => {
    expect(isMobile({product: '', userAgent: 'Android mobile', vendor: '',
      userAgentData: {mobile: false}})).toBeTrue();
    expect(isMobile({product: '', userAgent: 'Desktop', vendor: '',
      userAgentData: {mobile: true}})).toBeFalse();
    expect(isMobile({product: 'ReactNative', userAgent: '', vendor: ''})).toBeTrue();
  });
});
