# Plan: Restore Bare React Native Mobile Demo

## Overview
Restore the bare React Native mobile demo with reproducible dependencies, committed native scaffolds, mock demo inference, SVG pose playback, demo asset validation, and an ONNX-ready adapter boundary. The plan first pins the version/scaffold source of truth and restores `ios/`/`android/` from a temp scaffold so later package and config edits cannot be overwritten.

## Context
- VERIFIED (from `mobile/package.json`): mobile currently targets React Native `0.76.6`, React `18.3.1`, and `react-native-svg` `15.11.2`.
- VERIFIED (from `mobile/jest.config.js`): Jest references `ts-jest`, but `mobile/package.json` does not list `ts-jest` or `@types/jest`.
- VERIFIED (from repo tree): `mobile/ios/`, `mobile/android/`, and `mobile/package-lock.json` are not currently present.
- VERIFIED (from `mobile/.gitignore`): native directories are currently ignored, so `.gitignore` must be changed before committing bare scaffolds.
- VERIFIED (from `mobile/App.tsx`): “Load Demo” casts `InferenceAdapter` to `MockInferenceAdapter`, violating the adapter boundary.
- VERIFIED (from README/training contract): default mobile-v1 shapes are `audio_context [86,128]`, `pose_history [20,33,3]`, and `pose_target [20,33,3]`.

## Target Version Matrix
| Area | Target | Source of Truth |
|---|---:|---|
| React Native | `0.76.6` | existing `mobile/package.json`; verify against RN 0.76 docs before generation |
| React | `18.3.1` | existing `mobile/package.json`; RN 0.76 peer compatibility verification |
| `react-native-svg` | `15.11.2` | existing `mobile/package.json`; verify RN 0.76 compatibility |
| Jest | React Native preset/Babel transform, no `ts-jest` | chosen to match standard RN test transform path |
| TypeScript | current `^5.5.0` unless RN 0.76 docs require adjustment | verify before lockfile generation |
| Node/npm | Node `>=18`; record actual lockfile npm version | existing `mobile/package.json` engines |

## Design Decisions
- Generate React Native native scaffolds in a temporary directory and copy only `ios/` and `android/` into `mobile/`; never run a scaffold generator directly over the existing app.
- Use a version-specific React Native scaffold command, verified before execution, targeting app name `DanceApp`, Android package `com.danceapp`, and iOS bundle identifier `com.danceapp`.
- Commit native source scaffolds and Gradle wrapper files, but do not commit Pods, build outputs, DerivedData, Gradle caches, local.properties, keystores, or other generated/local artifacts.
- Use React Native’s Jest preset/Babel transform path instead of adding `ts-jest`.
- Keep demo loading outside inference via `DemoRepository.loadDefaultSample(): Promise<InferenceResult>` with runtime validation against `DEFAULT_MODEL_SPEC`.

## Success Criteria
- [ ] `cd mobile && rm -rf node_modules && npm ci` succeeds from a clean checkout.
- [ ] `cd mobile && CI=true npm test -- --runInBand` passes.
- [ ] `cd mobile && npm run typecheck` passes.
- [ ] `cd mobile && npm run lint` passes with lint scoped to app TypeScript/TSX source.
- [ ] Native scaffold fallback checks pass: expected iOS/Android files exist, identifiers match, Gradle wrapper exists, Podfile exists, and native build artifacts are ignored.
- [ ] When local native prerequisites are available, `cd mobile/ios && pod install` and one of `cd mobile && npm run ios` or `cd mobile && npm run android` succeeds.
- [ ] The app opens Home, “Load Demo” navigates to Player, and the bundled pose sequence animates with play/pause/step/reset/back controls.
- [ ] `uv run pytest tests/` still passes for the Python pipeline.

## Invariants
- Mobile model contract remains `audio_context [86,128]`, `pose_history [20,33,3]`, `pose_target [20,33,3]`, 33 joints, 3 coordinates, 20 FPS.
- UI and screens depend on interfaces/services, not `MockInferenceAdapter` concrete methods.
- ONNX runtime remains a stub; demo mode must work without adding `onnxruntime-react-native`.
- Audio picker and mel extraction remain explicit placeholders without native picker or permission scaffolding.
- Native folders are owned as RN 0.76.6 generated scaffolds; future RN upgrades must regenerate or diff native folders from the matching RN template rather than hand-editing broad generated sections.

### Task 1: Pin Scaffold and Dependency Source
**Files:**
- Modify: `mobile/README.md`
- Modify: `mobile/package.json`
- Modify: `mobile/.gitignore`

- [ ] Verify the RN 0.76.6 scaffold command and package compatibility against current React Native documentation before executing any generator.
- [ ] Document the exact scaffold generation command to use from a temp path: `npx @react-native-community/cli init DanceApp --version 0.76.6 --directory <temp>/DanceApp --package-name com.danceapp`, or update this command if current RN docs specify a different version-pinned syntax.
- [ ] Record target app identifiers: app name `DanceApp`, Android package `com.danceapp`, iOS bundle identifier `com.danceapp`.
- [ ] Decide native artifact policy in `mobile/.gitignore`: stop ignoring all of `android/` and `ios/`; ignore Pods, build outputs, Gradle caches, local.properties, DerivedData, and keystores.
- [ ] Keep scripts for `ios`, `android`, `start`, `test`, `lint`, and `typecheck`; scope `lint` to `App.tsx src --ext .ts,.tsx`.

### Task 2: Restore Native Bare Scaffolds Safely
**Files:**
- Create: `mobile/ios/`
- Create: `mobile/android/`
- Modify: `mobile/README.md`

- [ ] Generate the RN 0.76.6 scaffold only in a temporary directory using the verified Task 1 command; do not generate over `mobile/`.
- [ ] Copy only generated `ios/` and `android/` into `mobile/`, preserving existing `App.tsx`, `index.js`, package/config files, source files, and assets.
- [ ] Ensure native projects reference app name `DanceApp`, Android package `com.danceapp`, and iOS bundle identifier `com.danceapp`.
- [ ] Verify fallback native sanity without Xcode/Android Studio: expected Podfile, Xcode project/workspace inputs, Gradle wrapper, Android app module, package identifiers, and autolinking references are present.
- [ ] Document native validation as conditional on local prerequisites: `cd mobile/ios && pod install`, then `cd mobile && npm run ios` or `cd mobile && npm run android`.

### Task 3: Reconcile Package Lock and RN Config
**Files:**
- Modify: `mobile/package.json`
- Create: `mobile/package-lock.json`
- Modify: `mobile/tsconfig.json`
- Modify: `mobile/babel.config.js`
- Modify: `mobile/metro.config.js`
- Modify: `mobile/jest.config.js`
- Modify: `mobile/app.json`
- Modify: `mobile/index.js`
- Modify: `mobile/setup.sh`

- [ ] Align package versions with the verified matrix from Task 1 and the generated RN 0.76.6 scaffold expectations.
- [ ] Replace the current `ts-jest` Jest transform with the React Native preset/Babel transform strategy; add only required Jest typings/setup dependencies if tests need them.
- [ ] Ensure TypeScript supports strict app code, JSON imports, React Native JSX, and excludes generated native directories.
- [ ] Generate and commit `mobile/package-lock.json`.
- [ ] Validate reproducibility with `cd mobile && rm -rf node_modules && npm ci && CI=true npm test -- --runInBand && npm run typecheck`.

### Task 4: Restore Shared Domain Contracts
**Files:**
- Modify: `mobile/src/domain/types.ts`
- Modify: `mobile/src/domain/skeleton.ts`
- Modify: `mobile/src/domain/index.ts`
- Modify: `mobile/src/__tests__/skeleton.test.ts`

- [ ] Define or restore `PoseFrame`, `PoseSequence`, `ModelSpec`, `InferenceResult`, and `DemoSample`.
- [ ] Keep `DEFAULT_MODEL_SPEC` aligned to `[86,128]`, `[20,33,3]`, `[20,33,3]`, and 20 FPS.
- [ ] Restore MediaPipe 33-landmark skeleton connections and joint grouping helpers.
- [ ] Add tests asserting skeleton indices are in range and default model dimensions match the pipeline contract.
- [ ] Validate with `cd mobile && CI=true npm test -- skeleton --runInBand`.

### Task 5: Clarify Demo Loading Boundary
**Files:**
- Create: `mobile/src/demo/DemoRepository.ts`
- Create: `mobile/src/demo/index.ts`
- Create: `mobile/src/__tests__/demo-sample.test.ts`
- Modify: `mobile/src/inference/types.ts`
- Modify: `mobile/src/inference/mock.ts`
- Modify: `mobile/src/inference/onnx.ts`
- Modify: `mobile/src/inference/index.ts`
- Modify: `mobile/src/__tests__/mock-adapter.test.ts`

- [ ] Add `DemoRepository.loadDefaultSample(): Promise<InferenceResult>` that loads `mobile/assets/demo_sample.json`.
- [ ] Validate demo JSON at runtime against `DEFAULT_MODEL_SPEC`, including finite coordinates and exact `[20][33][3]` target shape.
- [ ] Keep `InferenceAdapter` focused on `initialise`, `infer`, `dispose`, `ready`, and model info; remove UI need for `inferDemoExact()`.
- [ ] Keep `MockInferenceAdapter` implementing `InferenceAdapter`, using demo data internally only for mock `infer()` output.
- [ ] Validate with `cd mobile && CI=true npm test -- mock-adapter demo-sample --runInBand`.

### Task 6: Restore Demo Asset Generation and Fixture Policy
**Files:**
- Modify: `mobile/assets/demo_sample.json`
- Modify: `mobile/scripts/regenerate_demo.py`
- Modify: `mobile/src/__tests__/demo-sample.test.ts`
- Modify: `mobile/README.md`

- [ ] Ensure `demo_sample.json` includes `pose_target`, optional `pose_history`, FPS, frame count, joint count, dimension count, duration, and sample metadata.
- [ ] Add tests asserting finite numeric coordinates, `pose_target [20][33][3]`, optional `pose_history [20][33][3]`, FPS `20`, frame count `20`, joint count `33`, and metadata consistency.
- [ ] Restore `regenerate_demo.py` so it rebuilds the asset from `output/training/metadata.jsonl` and fails clearly when source arrays are missing or malformed.
- [ ] Document that regeneration requires local training outputs; committed `demo_sample.json` is the small fixture used for clean-checkout tests.
- [ ] Validate with `cd mobile && CI=true npm test -- demo-sample --runInBand`.

### Task 7: Restore Audio Placeholders With Tests
**Files:**
- Modify: `mobile/src/audio/filePicker.ts`
- Modify: `mobile/src/audio/melExtractor.ts`
- Modify: `mobile/src/audio/index.ts`
- Create: `mobile/src/__tests__/audio.test.ts`

- [ ] Restore minimal placeholder APIs for audio file selection without adding native picker dependencies or platform permission code.
- [ ] Restore mel extractor interface/stub that documents and validates the expected `[86][128]` mel window shape.
- [ ] Ensure unsupported audio flows fail with clear, user-facing errors.
- [ ] Add tests covering unsupported file picking, mel extractor output shape, invalid mel shape rejection, and clear error messages.
- [ ] Validate with `cd mobile && CI=true npm test -- audio --runInBand && npm run typecheck`.

### Task 8: Restore Pose Playback Components
**Files:**
- Modify: `mobile/src/playback/PoseRenderer.tsx`
- Modify: `mobile/src/playback/usePlayback.ts`
- Modify: `mobile/src/playback/index.ts`
- Modify: `mobile/src/__tests__/playback.test.ts`

- [ ] Restore `PoseRenderer` using `react-native-svg` lines and circles over `SKELETON_CONNECTIONS`.
- [ ] Preserve auto-fit viewport scaling and y-axis screen-coordinate conversion.
- [ ] Restore `usePlayback` with play, pause, reset, step forward, step backward, looping, and FPS timing.
- [ ] Add tests for frame stepping, looping, reset behavior, empty-sequence safety, and at least one joint changing across demo frames.
- [ ] Validate with `cd mobile && CI=true npm test -- playback --runInBand`.

### Task 9: Restore Screens and App Flow Tests
**Files:**
- Modify: `mobile/App.tsx`
- Modify: `mobile/src/screens/HomeScreen.tsx`
- Modify: `mobile/src/screens/PlayerScreen.tsx`
- Modify: `mobile/src/screens/index.ts`
- Create: `mobile/src/__tests__/app-flow.test.tsx`

- [ ] Restore root app state for adapter initialisation, demo repository initialisation, error display, Home/Player switching, and cleanup on unmount.
- [ ] Implement “Load Demo” through `DemoRepository`, not by casting `InferenceAdapter` to `MockInferenceAdapter`.
- [ ] Restore `HomeScreen` with model status, “Load Demo”, and explicit placeholder audio-pick action.
- [ ] Restore `PlayerScreen` with SVG pose view, playback controls, frame counter, source metadata, and back navigation.
- [ ] Add React Native Testing Library tests for Home → Load Demo → Player, error display path, placeholder audio action, back navigation, and frame counter/control visibility.

### Task 10: Document Native Maintenance and Run Final Validation
**Files:**
- Modify: `mobile/README.md`
- Modify: `README.md`

- [ ] Update `mobile/README.md` with architecture, clean install, exact scaffold generation/restoration policy, native artifact ignore rules, native setup, JS validation, native run commands, demo regeneration, limitations, and ONNX integration path.
- [ ] Add a short root `README.md` section or bullet linking to `mobile/README.md` for the mobile React Native demo.
- [ ] Run final mobile validation: `cd mobile && rm -rf node_modules && npm ci && CI=true npm test -- --runInBand && npm run typecheck && npm run lint`.
- [ ] Run final native fallback validation by checking committed native files, identifiers, Gradle wrapper, Podfile, and ignored generated artifacts.
- [ ] Run final Python validation: `uv run pytest tests/`.
- [ ] When local prerequisites are available, perform manual QA on one native target: Home loads, Load Demo opens Player, frame index advances during play, step changes frame, reset returns to frame 0, rendered pose stays in viewport, back returns Home, and at least one joint position visibly changes over time.
