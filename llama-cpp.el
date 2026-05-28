;;; llama-cpp.el --- Local LLM inference via llama.cpp server  -*- lexical-binding: t; -*-

;; Copyright (C) 2025 Linghan Zhong

;; Author: Linghan Zhong
;; Keywords: tools, ai, llm, llama, gptel
;; Version: 0.1.0
;; Package-Requires: ((emacs "29.1"))

;; This file is not part of GNU Emacs.

;; Commentary:

;; Manage local LLM inference through llama.cpp server from within Emacs.
;; Provides model registry, GGUF download, server lifecycle management,
;; automatic hardware detection, and optional gptel integration.
;;
;; The package builds and uses its own local llama.cpp in <gguf-dir>/llama.cpp/,
;; so no system-wide installation is needed. This ensures Mamba/SSM model
;; support (required by Qwen3.5 and similar hybrid architectures).
;;
;; Quick start:
;;   M-x llama-cpp-build          - build llama.cpp from source (first time)
;;   M-x llama-cpp-download-model  - download a GGUF model
;;   M-x llama-cpp-start-server    - start llama-server with a model
;;   M-x llama-cpp-stop-server     - stop the running server
;;
;; External tools required:
;;   - cmake, clang/git (for building llama.cpp)
;;   - curl (for GGUF downloads)

;;; Code:

(require 'url)
(require 'cl-lib)

;; Optional gptel integration — declare variables to avoid byte-compile warnings
(defvar gptel--known-backends nil)
(defvar gptel-backend nil)
(defvar gptel-model nil)
(declare-function gptel-make-openai "gptel-openai")


;; ── Customization ────────────────────────────────────────────────────────

(defgroup llama-cpp nil
  "Local LLM inference via llama.cpp server."
  :group 'tools)

(defcustom llama-cpp-gguf-dir nil
  "Directory for storing GGUF model files and the local llama.cpp build.
When nil, uses $GGUF_DIR env var or falls back to ~/.gguf."
  :type '(choice (directory :tag "Directory")
                 (const :tag "Use $GGUF_DIR or ~/.gguf" nil))
  :group 'llama-cpp)

(defcustom llama-cpp-default-port 8080
  "Default port for llama-server."
  :type 'integer
  :group 'llama-cpp)

(defcustom llama-cpp-default-ctx 32768
  "Default context size for llama-server."
  :type 'integer
  :group 'llama-cpp)

(defcustom llama-cpp-default-parallel 1
  "Default number of parallel sequences (-np) for llama-server."
  :type 'integer
  :group 'llama-cpp)

(defcustom llama-cpp-default-gpu-layers nil
  "Default number of GPU layers (-ngl).
When nil, auto-detect based on hardware."
  :type '(choice (integer :tag "Number of layers")
                 (const :tag "Auto-detect" nil))
  :group 'llama-cpp)

(defcustom llama-cpp-curl-program "curl"
  "Path to the curl executable for downloading GGUF files."
  :type 'string
  :group 'llama-cpp)

(defcustom llama-cpp-health-timeout 120.0
  "Maximum seconds to wait for llama-server health check."
  :type 'float
  :group 'llama-cpp)

(defcustom llama-cpp-health-interval 2.0
  "Seconds between health check polls."
  :type 'float
  :group 'llama-cpp)

(defcustom llama-cpp-default-model 'qwen3.5-4b-q4_k_m
  "Default model symbol for `llama-cpp-ensure-server'."
  :type 'symbol
  :group 'llama-cpp)

(defcustom llama-cpp-default-server-args nil
  "Extra arguments passed to every llama-server invocation.
Either a string (split on whitespace) or a list of strings.
Argument order on the llama-server command line is:
  base flags (--no-mmap, -m, -c, --port, -np, -ngl)
  → `llama-cpp-default-server-args' (this var)
  → the model's `:extra-server-args' in `llama-cpp-models'
  → the EXTRA-ARGS argument passed to `llama-cpp-start-server'.
llama.cpp's later-wins semantics mean per-model entries override
this default, and caller-supplied args override both."
  :type '(choice (string :tag "Args string")
                 (repeat string)
                 (const :tag "None" nil))
  :group 'llama-cpp)

(defcustom llama-cpp-cmake-flags
  (cond ((eq system-type 'darwin) "-DGGML_METAL=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++")
        ((eq system-type 'gnu/linux) "-DGGML_CUDA=ON"))
  "CMake flags for building llama.cpp from source.
Used by `llama-cpp-build'. Adjust for your hardware
(e.g. -DGGML_CUDA=ON, -DGGML_METAL=ON, -DGGML_HIPBLAS=ON)."
  :type 'string
  :group 'llama-cpp)

(defcustom llama-cpp-install-curl-command
  (cond ((eq system-type 'darwin) "brew install curl")
        ((eq system-type 'gnu/linux) "sudo apt install curl"))
  "Shell command to install curl."
  :type 'string
  :group 'llama-cpp)


;; ── Model Registry ──────────────────────────────────────────────────────

(defcustom llama-cpp-models
  '((qwen3.5-4b-q4_k_m
     . (:model-type "qwen3.5" :model-tag "4b"
         :repo "bartowski/Qwen_Qwen3.5-4B-GGUF"
         :files ("Qwen_Qwen3.5-4B-Q4_K_M.gguf")))
    (gpt-oss-20b-q8_0
     . (:model-type "gpt-oss" :model-tag "20b"
         :repo "bartowski/openai_gpt-oss-20b-GGUF"
         :files ("openai_gpt-oss-20b-Q8_0.gguf"))))
  "Alist of llama.cpp GGUF model definitions.
Each key is a symbol used as the model identifier.
Each value is a plist with keys:
  :model-type         String, used for directory structure
  :model-tag          String, used for directory structure
  :repo               HuggingFace repo ID
  :files              List of GGUF filenames within the repo
  :extra-server-args  Optional string of extra llama-server args

On-disk layout: <gguf-dir>/<model-type>/<model-tag>/<symbol>.gguf"
  :type '(alist :key-type symbol :value-type plist)
  :group 'llama-cpp)


;; ── Internal State ───────────────────────────────────────────────────────

(defvar llama-cpp--servers nil
  "Alist of running llama-server instances.
Key: model symbol from `llama-cpp-models'.
Value: plist with keys
  :process     The server process object.
  :port        Integer port the server is listening on.
  :buffer-name String name of the server stdout buffer.
  :ready-hook  List of zero-arg functions to run when this server is
               ready. Drained after the gptel backend is registered.
  :last-args   Plist of args used for the last start, for restart.")

(defvar llama-cpp--download-queue nil
  "Queue of remaining files to download for current model.")

(defvar llama-cpp--download-model nil
  "Symbol of the model currently being downloaded.")

(defvar llama-cpp--start-after-download nil
  "If non-nil, start the server asynchronously after download completes.")

(defvar llama-cpp--download-buffer-name "*llama-cpp-download*"
  "Name of the download output buffer.")

(defvar llama-cpp--build-buffer-name "*llama-cpp-build*"
  "Name of the build output buffer.")

(defvar llama-cpp--action-after-build nil
  "Function to call after a successful build, or nil.")


;; ── Helper Functions ─────────────────────────────────────────────────────

(defun llama-cpp--gguf-dir ()
  "Resolve the GGUF storage directory."
  (or llama-cpp-gguf-dir
      (getenv "GGUF_DIR")
      (expand-file-name "~/.gguf")))

(defun llama-cpp--build-dir ()
  "Return the local llama.cpp build directory."
  (expand-file-name "llama.cpp" (llama-cpp--gguf-dir)))

(defun llama-cpp--server-program ()
  "Return the local llama-server executable path."
  (expand-file-name "bin/llama-server" (llama-cpp--build-dir)))

(defun llama-cpp--split-program ()
  "Return the local llama-gguf-split executable path."
  (expand-file-name "bin/llama-gguf-split" (llama-cpp--build-dir)))

(defun llama-cpp-model-info (model)
  "Look up MODEL (a symbol) in `llama-cpp-models'. Return its plist."
  (or (alist-get model llama-cpp-models)
      (error "Model %s not found in llama-cpp-models" model)))

(defun llama-cpp-model-path (model)
  "Return the absolute path where MODEL's merged GGUF should reside."
  (let* ((info (llama-cpp-model-info model))
         (model-type (plist-get info :model-type))
         (model-tag (plist-get info :model-tag)))
    (expand-file-name
     (concat (symbol-name model) ".gguf")
     (expand-file-name model-tag
                       (expand-file-name model-type
                                         (llama-cpp--gguf-dir))))))

(defun llama-cpp-model-dir (model)
  "Return the directory containing MODEL's GGUF file."
  (file-name-directory (llama-cpp-model-path model)))

(defun llama-cpp-model-downloaded-p (model)
  "Return non-nil if MODEL's GGUF file exists on disk."
  (file-exists-p (llama-cpp-model-path model)))

(defun llama-cpp--model-list ()
  "Return list of model symbol names as strings for completion."
  (mapcar (lambda (entry) (symbol-name (car entry))) llama-cpp-models))

(defun llama-cpp--read-model (prompt)
  "Read a model name from the registry with PROMPT."
  (let ((choice (completing-read prompt (llama-cpp--model-list) nil t)))
    (intern choice)))


;; ── Multi-server helpers ────────────────────────────────────────────────

(defun llama-cpp--server-entry (model)
  "Return the server entry plist for MODEL, or nil."
  (alist-get model llama-cpp--servers))

(defun llama-cpp--server-running-p (model)
  "Return non-nil if a llama-server for MODEL is live."
  (let ((proc (plist-get (llama-cpp--server-entry model) :process)))
    (and proc (process-live-p proc))))

(defun llama-cpp--running-models ()
  "Return list of model symbols whose llama-server is live."
  (cl-loop for (model . _entry) in llama-cpp--servers
           when (llama-cpp--server-running-p model)
           collect model))

(defun llama-cpp--server-buffer-name (model)
  "Return the stdout buffer name for MODEL's llama-server."
  (format "*llama-server:%s*" model))

(defun llama-cpp--read-running-model (prompt)
  "Read a model from currently running servers with PROMPT.
Errors if no servers are running. Returns the single model when only
one is running."
  (let ((running (llama-cpp--running-models)))
    (cond
     ((null running) (user-error "No llama-server is running"))
     ((= 1 (length running)) (car running))
     (t (intern (completing-read prompt
                                 (mapcar #'symbol-name running)
                                 nil t))))))

(defun llama-cpp-gptel-backend-name (model)
  "Return the gptel backend name string for MODEL's llama-server."
  (format "llama-cpp:%s" model))

(defun llama-cpp-gptel-backend (model)
  "Return the registered gptel backend object for MODEL, or nil."
  (when (and (featurep 'gptel) (boundp 'gptel--known-backends))
    (alist-get (llama-cpp-gptel-backend-name model)
               gptel--known-backends nil nil #'equal)))

(defun llama-cpp-add-ready-hook (model fn)
  "Register FN to run when MODEL's llama-server is ready.
If MODEL's server is already live, FN is called immediately."
  (if (llama-cpp--server-running-p model)
      (funcall fn)
    (let ((entry (or (llama-cpp--server-entry model) '())))
      (setf (alist-get model llama-cpp--servers)
            (plist-put entry :ready-hook
                       (cons fn (plist-get entry :ready-hook)))))))


;; ── Port Detection ───────────────────────────────────────────────────────

(defun llama-cpp-find-port (&optional start-port)
  "Find the first available TCP port starting from START-PORT.
Scans up to 100 ports. Returns the port number."
  (let ((port (or start-port llama-cpp-default-port)))
    (cl-loop for p from port to (+ port 99)
             when (llama-cpp--port-available-p p)
             return p
             finally (error "No available port found in range %d-%d"
                            port (+ port 99)))))

(defun llama-cpp--port-available-p (port)
  "Return non-nil if TCP PORT is bindable on IPv4 127.0.0.1.
Matches the address llama-server binds to by default, so the probe
catches conflicts the server itself would hit. (Probing \"localhost\"
is unreliable on macOS — it may resolve to ::1 and falsely succeed
when IPv4 127.0.0.1 is already taken.)"
  (condition-case nil
      (let ((proc (make-network-process
                   :name "llama-cpp-port-probe"
                   :server t
                   :host "127.0.0.1"
                   :service port)))
        (delete-process proc)
        t)
    (error nil)))


;; ── Hardware Detection ───────────────────────────────────────────────────

(defun llama-cpp-detect-gpu-layers ()
  "Detect GPU layers based on system hardware.
Returns an integer: 99 for Metal/CUDA/ROCm, 0 for CPU-only.
Returns `llama-cpp-default-gpu-layers' when non-nil."
  (or llama-cpp-default-gpu-layers
      (cond
       ((eq system-type 'darwin)
        (if (string-match-p "aarch64" system-configuration)
            99    ; Apple Silicon Metal
          0))    ; Intel Mac
       ((eq system-type 'gnu/linux)
        (cond
         ((llama-cpp--nvidia-available-p) 99)
         ((llama-cpp--rocm-available-p) 99)
         (t 0)))
       (t 0))))

(defun llama-cpp--nvidia-available-p ()
  "Return non-nil if NVIDIA GPU is detected via nvidia-smi."
  (eq 0 (call-process "nvidia-smi" nil nil nil
                       "--query-gpu" "name" "--format" "csv,noheader")))

(defun llama-cpp--rocm-available-p ()
  "Return non-nil if AMD ROCm GPU is detected via rocm-smi."
  (with-temp-buffer
    (and (eq 0 (call-process "rocm-smi" nil t nil "--showid" "--csv"))
         (> (count-lines (point-min) (point-max)) 1))))


;; ── Dependency Checks ────────────────────────────────────────────────────

(defun llama-cpp--ensure-dep (program install-command &optional no-error)
  "Check that PROGRAM is installed; prompt to install if not.
Offers the default INSTALL-COMMAND but lets the user edit it.
When NO-ERROR is non-nil, return nil instead of erroring on decline."
  (if (executable-find program)
      t
    (let* ((default-cmd install-command)
           (cmd (read-string (format "%s not found. Install command: " program)
                             default-cmd)))
      (if (string-empty-p cmd)
          (if no-error nil (error "%s is required but not installed" program))
        (message "Installing %s..." program)
        (with-temp-buffer
          (let ((exit-code (call-process-shell-command cmd nil t nil)))
            (if (eq exit-code 0)
                (message "%s installed successfully" program)
              (let ((output (buffer-string)))
                (pop-to-buffer (current-buffer))
                (error "Installation failed (exit code %d):\n%s" exit-code output)))))))))

(defun llama-cpp--ensure-server-deps ()
  "Check that llama-server is available at the local build path.
If not found, automatically start building and defer the calling action.
Returns nil if a build was triggered (caller should abort), t if ready."
  (let ((prog (llama-cpp--server-program)))
    (if (file-executable-p prog)
        t
      (message "llama-server not found, building llama.cpp from source...")
      (unless llama-cpp--action-after-build
        (setq llama-cpp--action-after-build
              (lambda ()
                (if (file-executable-p (llama-cpp--server-program))
                    (llama-cpp-start-server-async llama-cpp-default-model)
                  (error "Build succeeded but llama-server not found at %s"
                         (llama-cpp--server-program))))))
      (llama-cpp-build)
      nil)))

(defun llama-cpp--ensure-download-deps ()
  "Check that curl is installed; prompt to install if not."
  (llama-cpp--ensure-dep llama-cpp-curl-program
                         llama-cpp-install-curl-command))

(defun llama-cpp--ensure-split-dep ()
  "Check that llama-gguf-split is available at the local build path.
If not found, automatically start building."
  (let ((prog (llama-cpp--split-program)))
    (unless (file-executable-p prog)
      (message "llama-gguf-split not found, building llama.cpp from source...")
      (llama-cpp-build)
      nil)))


;; ── Build ─────────────────────────────────────────────────────────────────

;;;###autoload
(defun llama-cpp-build ()
  "Build llama.cpp from source into the local build directory.
Clones the repo into <gguf-dir>/llama.cpp/src, runs cmake with
`llama-cpp-cmake-flags', and copies binaries to <gguf-dir>/llama.cpp/bin/.
Runs asynchronously — check *llama-cpp-build* buffer for progress."
  (interactive)
  (let* ((build-dir (llama-cpp--build-dir))
         (src-dir (expand-file-name "src" build-dir))
         (bin-dir (expand-file-name "bin" build-dir))
         (cmake-flags (read-string "CMake flags: " llama-cpp-cmake-flags))
         (buf (get-buffer-create llama-cpp--build-buffer-name)))
    (setq llama-cpp-cmake-flags cmake-flags)
    (make-directory bin-dir t)
    (with-current-buffer buf (erase-buffer))
    (display-buffer buf '(display-buffer-pop-up-window))
    (message "Building llama.cpp...")
    (make-process
     :name "llama-cpp-build"
     :buffer buf
     :command
     (list "sh" "-c"
           (concat
            "set -e; "
            (if (file-exists-p (expand-file-name "CMakeLists.txt" src-dir))
                (format "cd %s && git pull; " (shell-quote-argument src-dir))
              (format "git clone https://github.com/ggml-org/llama.cpp %s; "
                      (shell-quote-argument src-dir)))
            (format "cd %s && cmake -B build %s && cmake --build build --config Release -j$(nproc 2>/dev/null || sysctl -n hw.ncpu) && "
                    (shell-quote-argument src-dir) cmake-flags)
            (format "cp %s/build/bin/llama-server %s && cp %s/build/bin/llama-gguf-split %s"
                    (shell-quote-argument src-dir)
                    (shell-quote-argument bin-dir)
                    (shell-quote-argument src-dir)
                    (shell-quote-argument bin-dir))))
     :sentinel (lambda (_proc event)
                 (cond
                  ((string-match-p "finished" event)
                   (message "llama.cpp build complete: %s" bin-dir)
                   (when llama-cpp--action-after-build
                     (let ((fn llama-cpp--action-after-build))
                       (setq llama-cpp--action-after-build nil)
                       (funcall fn))))
                  ((string-match-p "exited abnormally" event)
                   (setq llama-cpp--action-after-build nil)
                   (message "llama.cpp build failed. Check %s" llama-cpp--build-buffer-name)
                   (pop-to-buffer llama-cpp--build-buffer-name)))))))


;; ── Download ─────────────────────────────────────────────────────────────

;;;###autoload
(defun llama-cpp-download-model (model)
  "Download MODEL's GGUF file from HuggingFace.
MODEL is a symbol from `llama-cpp-models'.
Interactively, prompt with completing-read."
  (interactive (list (llama-cpp--read-model "Download model: ")))
  (let* ((info (llama-cpp-model-info model))
         (model-path (llama-cpp-model-path model))
         (model-dir (llama-cpp-model-dir model))
         (files (plist-get info :files)))
    (if (file-exists-p model-path)
        (message "Model already downloaded: %s" model-path)
      (llama-cpp--ensure-download-deps)
      (make-directory model-dir t)
      (setq llama-cpp--download-model model
            llama-cpp--download-queue (copy-sequence files))
      (llama-cpp--download-next-file info model-dir model-path))))

(defun llama-cpp--download-next-file (info model-dir model-path)
  "Download the next file from the download queue using curl.
INFO is the model plist, MODEL-DIR is the target directory,
MODEL-PATH is the final canonical path for the merged GGUF."
  (if (null llama-cpp--download-queue)
      (llama-cpp--finalize-download info model-dir model-path)
    (let* ((file (pop llama-cpp--download-queue))
           (repo (plist-get info :repo))
           (url (format "https://huggingface.co/%s/resolve/main/%s" repo file))
           (dest (expand-file-name file model-dir))
           (part-file (concat dest ".part"))
           (buf (get-buffer-create llama-cpp--download-buffer-name)))
      (with-current-buffer buf (erase-buffer))
      (display-buffer buf '(display-buffer-pop-up-window))
      (message "Downloading %s from %s..." file repo)
      (make-process
       :name "llama-cpp-download"
       :buffer buf
       :command (list "sh" "-c"
                      (format "%s -L --progress-bar -o %s %s 2>&1"
                              (shell-quote-argument llama-cpp-curl-program)
                              (shell-quote-argument part-file)
                              (shell-quote-argument url)))
       :sentinel (lambda (_proc event)
                   (llama-cpp--download-sentinel
                    event info model-dir model-path dest part-file))
       :filter #'llama-cpp--download-filter))))

(defun llama-cpp--download-filter (proc output)
  "Process filter for download. Handle \\r progress bars from curl."
  (when (buffer-live-p (process-buffer proc))
    (with-current-buffer (process-buffer proc)
      (let ((inhibit-read-only t))
        (if (string-match-p "\r" output)
            (let ((segments (split-string output "\r" t)))
              (when (> (buffer-size) 0)
                (goto-char (point-max))
                (delete-region (line-beginning-position) (point)))
              (dolist (seg segments)
                (unless (string-empty-p seg)
                  (goto-char (point-max))
                  (insert seg))))
          (goto-char (point-max))
          (insert output))))))

(defun llama-cpp--download-sentinel (event info model-dir model-path dest part-file)
  "Handle download process EVENT. Continue queue or finalize.
DEST is the final filename for this download, PART-FILE is the temp path."
  (cond
   ((string-match-p "finished" event)
    (when (file-exists-p part-file)
      (rename-file part-file dest t))
    (llama-cpp--download-next-file info model-dir model-path))
   ((string-match-p "exited abnormally" event)
    (message "Download failed: %s" (string-trim event))
    (pop-to-buffer llama-cpp--download-buffer-name)
    (when (file-exists-p part-file)
      (delete-file part-file))
    (setq llama-cpp--download-queue nil
          llama-cpp--download-model nil
          llama-cpp--start-after-download nil))))

(defun llama-cpp--finalize-download (info model-dir model-path)
  "Rename or merge downloaded files into MODEL-PATH."
  (let ((files (plist-get info :files))
        (pending-start llama-cpp--start-after-download))
    (setq llama-cpp--download-model nil
          llama-cpp--start-after-download nil)
    (if (= (length files) 1)
        (let* ((downloaded-path (expand-file-name (car files) model-dir))
               (canonical-name (file-name-nondirectory model-path)))
          (unless (string= (file-name-nondirectory downloaded-path) canonical-name)
            (rename-file downloaded-path model-path))
          (message "Download complete: %s" model-path)
          (when pending-start
            (llama-cpp-start-server-async pending-start)))
      (let ((first-file (expand-file-name (car files) model-dir)))
        (llama-cpp--ensure-split-dep)
        (make-process
         :name "llama-cpp-merge"
         :buffer (get-buffer-create llama-cpp--download-buffer-name)
         :command (list (llama-cpp--split-program)
                        "--merge" first-file model-path)
         :sentinel (lambda (_proc event)
                     (if (string-match-p "finished" event)
                         (progn
                           (message "Merge complete: %s" model-path)
                           (when pending-start
                             (llama-cpp-start-server-async pending-start)))
                       (when (string-match-p "exited abnormally" event)
                         (message "Merge failed: %s" event)))))))))


;; ── Server Lifecycle ─────────────────────────────────────────────────────

(defun llama-cpp--normalize-args (args)
  "Normalize ARGS (string or list) to a list of strings, or nil."
  (cond
   ((null args) nil)
   ((stringp args) (split-string args nil t))
   ((listp args) args)
   (t (error "llama-cpp: server args must be string or list, got %S" args))))

(defun llama-cpp--build-cmd (model model-path info effective-ctx effective-parallel effective-gpu port extra-args)
  "Build the llama-server command list."
  (append
   (list (llama-cpp--server-program)
         "--no-mmap"
         "-m" model-path
         "-c" (number-to-string effective-ctx)
         "--port" (number-to-string port)
         "-np" (number-to-string effective-parallel))
   (when effective-gpu
     (list "-ngl" (number-to-string effective-gpu)))
   (llama-cpp--normalize-args llama-cpp-default-server-args)
   (llama-cpp--normalize-args (plist-get info :extra-server-args))
   (llama-cpp--normalize-args extra-args)))

;;;###autoload
(defun llama-cpp-start-server (model &optional ctx parallel gpu-layers extra-args)
  "Start llama-server with MODEL.
MODEL is a symbol from `llama-cpp-models'.
CTX is context size (default `llama-cpp-default-ctx').
PARALLEL is number of parallel slots (default `llama-cpp-default-parallel').
GPU-LAYERS overrides auto-detection.
EXTRA-ARGS is a string of additional server arguments.
Errors if a server for MODEL is already running, but a server for a
different model may run concurrently on its own port.
Interactively, prompt for MODEL."
  (interactive (list (llama-cpp--read-model "Start server with model: ")))
  (when (llama-cpp--ensure-server-deps)
    (when (llama-cpp--server-running-p model)
      (error "Server for %s already running on port %d. Stop it first with `llama-cpp-stop-server'"
             model (plist-get (llama-cpp--server-entry model) :port)))
    (let* ((model-path (llama-cpp-model-path model))
           (info (llama-cpp-model-info model))
           (effective-ctx (or ctx llama-cpp-default-ctx))
           (effective-parallel (or parallel llama-cpp-default-parallel))
           (effective-gpu (or gpu-layers (llama-cpp-detect-gpu-layers)))
           (port (llama-cpp-find-port))
           (buffer-name (llama-cpp--server-buffer-name model))
           (cmd (llama-cpp--build-cmd model model-path info
                  effective-ctx effective-parallel effective-gpu port extra-args))
           (prior-hook (plist-get (llama-cpp--server-entry model) :ready-hook)))
      (unless (file-exists-p model-path)
        (error "Model not downloaded: %s. Run `llama-cpp-download-model' first." model-path))
      (let ((proc (make-process
                   :name (format "llama-server:%s" model)
                   :buffer (get-buffer-create buffer-name)
                   :command cmd
                   :sentinel #'llama-cpp--server-sentinel
                   :noquery nil)))
        (process-put proc 'llama-cpp-model model)
        (setf (alist-get model llama-cpp--servers)
              (list :process proc
                    :port port
                    :buffer-name buffer-name
                    :ready-hook prior-hook
                    :last-args (list :model model
                                     :ctx effective-ctx
                                     :parallel effective-parallel
                                     :gpu-layers effective-gpu
                                     :extra-args extra-args))))
      (message "Starting llama-server on port %d with model %s..." port model)
      (llama-cpp--wait-for-health-async port model))))

;;;###autoload
(defun llama-cpp-stop-server (&optional model)
  "Stop the llama-server for MODEL.
Interactively, prompt among running models (or pick the only one)."
  (interactive (list (llama-cpp--read-running-model "Stop server for: ")))
  (let* ((entry (llama-cpp--server-entry model))
         (proc (plist-get entry :process)))
    (if (not (and proc (process-live-p proc)))
        (message "No llama-server running for %s" model)
      (let ((pid (process-id proc)))
        (signal-process pid 'TERM)
        (cl-loop repeat 50
                 for stopped = (not (process-live-p proc))
                 while (not stopped)
                 do (accept-process-output nil 0.1)
                 finally
                 (when (not stopped)
                   (signal-process pid 'KILL)))
        ;; Sentinel normally clears the entry, but be defensive in case it
        ;; hasn't fired yet (TERM/KILL can race).
        (setq llama-cpp--servers (assq-delete-all model llama-cpp--servers))
        (message "llama-server for %s stopped" model)))))

;;;###autoload
(defun llama-cpp-restart-server (&optional model)
  "Restart MODEL's llama-server with its last used args.
Interactively, prompt among running models."
  (interactive (list (llama-cpp--read-running-model "Restart server for: ")))
  (let ((args (plist-get (llama-cpp--server-entry model) :last-args)))
    (unless args
      (error "No previous start recorded for %s" model))
    (llama-cpp-stop-server model)
    (apply #'llama-cpp-start-server-async
           (plist-get args :model)
           (list (plist-get args :ctx)
                 (plist-get args :parallel)
                 (plist-get args :gpu-layers)
                 (plist-get args :extra-args)))))

;;;###autoload
(defun llama-cpp-server-status ()
  "Display the status of every running llama-server."
  (interactive)
  (let ((running (llama-cpp--running-models)))
    (if (null running)
        (message "No llama-server running")
      (message
       "%s"
       (mapconcat
        (lambda (model)
          (let* ((entry (llama-cpp--server-entry model))
                 (proc (plist-get entry :process))
                 (port (plist-get entry :port))
                 (health (llama-cpp--check-health port)))
            (format "%s: port=%d pid=%d health=%s"
                    model port (process-id proc) (or health "unknown"))))
        running "\n")))))

;;;###autoload
(defun llama-cpp-ensure-server (&optional model)
  "Start llama-server for MODEL if not already running.
If MODEL is nil, prompt for one. If the model is not downloaded,
offers to download it first. If llama-server is not built, triggers
a build and starts the server automatically when done.
Everything runs asynchronously — Emacs stays responsive.
Callers can register zero-arg callbacks via `llama-cpp-add-ready-hook'
to be notified when MODEL's server is ready."
  (interactive)
  (let ((model (or model (llama-cpp--read-model "Ensure server for model: "))))
    (cond
     ((llama-cpp--server-running-p model)
      (message "Server already running for %s on port %d"
               model (plist-get (llama-cpp--server-entry model) :port)))
     ((llama-cpp-model-downloaded-p model)
      (setq llama-cpp--action-after-build
            (lambda ()
              (if (file-executable-p (llama-cpp--server-program))
                  (llama-cpp-start-server-async model)
                (error "Build succeeded but llama-server not found at %s"
                       (llama-cpp--server-program)))))
      (llama-cpp-start-server-async model))
     ((yes-or-no-p (format "Model %s not downloaded. Download now? " model))
      (setq llama-cpp--start-after-download model)
      (llama-cpp-download-model model))
     (t
      (error "Model %s is required but not downloaded" model)))
    model))


;; ── Async Server Start ──────────────────────────────────────────────────

(defun llama-cpp-start-server-async (model &optional ctx parallel gpu-layers extra-args)
  "Start llama-server for MODEL asynchronously.
Like `llama-cpp-start-server' but returns immediately and polls health
in the background. Registers a per-model gptel backend named via
`llama-cpp-gptel-backend-name' when ready. Does not mutate the global
`gptel-backend' / `gptel-model'; set those buffer-locally per chat."
  (when (llama-cpp--ensure-server-deps)
    (unless (llama-cpp--server-running-p model)
      (let* ((model-path (llama-cpp-model-path model))
             (info (llama-cpp-model-info model))
             (effective-ctx (or ctx llama-cpp-default-ctx))
             (effective-parallel (or parallel llama-cpp-default-parallel))
             (effective-gpu (or gpu-layers (llama-cpp-detect-gpu-layers)))
             (port (llama-cpp-find-port))
             (buffer-name (llama-cpp--server-buffer-name model))
             (cmd (llama-cpp--build-cmd model model-path info
                    effective-ctx effective-parallel effective-gpu port extra-args))
             (prior-hook (plist-get (llama-cpp--server-entry model) :ready-hook)))
        (unless (file-exists-p model-path)
          (error "Model not downloaded: %s. Run `llama-cpp-download-model' first." model-path))
        (let ((proc (make-process
                     :name (format "llama-server:%s" model)
                     :buffer (get-buffer-create buffer-name)
                     :command cmd
                     :sentinel #'llama-cpp--server-sentinel
                     :noquery nil)))
          (process-put proc 'llama-cpp-model model)
          (setf (alist-get model llama-cpp--servers)
                (list :process proc
                      :port port
                      :buffer-name buffer-name
                      :ready-hook prior-hook
                      :last-args (list :model model
                                       :ctx effective-ctx
                                       :parallel effective-parallel
                                       :gpu-layers effective-gpu
                                       :extra-args extra-args))))
        (message "Starting llama-server on port %d with model %s..." port model)
        (llama-cpp--wait-for-health-async port model)))))

(defun llama-cpp--wait-for-health-async (port model)
  "Poll health endpoint on PORT for MODEL asynchronously.
Registers the gptel backend when healthy, then drains the ready-hook."
  (let* ((entry (llama-cpp--server-entry model))
         (proc (plist-get entry :process)))
    (cond
     ((not (and proc (process-live-p proc)))
      (message "llama-server for %s died during startup. Check buffer %s"
               model (or (plist-get entry :buffer-name)
                         (llama-cpp--server-buffer-name model)))
      (setq llama-cpp--servers (assq-delete-all model llama-cpp--servers)))
     ((llama-cpp--check-health port)
      (llama-cpp--update-gptel-backend port model)
      (message "llama-server for %s ready on port %d" model port)
      (llama-cpp--run-ready-hook model))
     (t
      (run-at-time llama-cpp-health-interval nil
                   #'llama-cpp--wait-for-health-async port model)))))

(defun llama-cpp--run-ready-hook (model)
  "Run and clear MODEL's ready-hook."
  (let* ((entry (llama-cpp--server-entry model))
         (hooks (plist-get entry :ready-hook)))
    (dolist (fn hooks)
      (condition-case err
          (funcall fn)
        (error
         (message "llama-cpp ready hook error for %s: %s"
                  model (error-message-string err)))))
    (when entry
      (setf (alist-get model llama-cpp--servers)
            (plist-put entry :ready-hook nil)))))


;; ── Server Internals ─────────────────────────────────────────────────────

(defun llama-cpp--server-sentinel (process event)
  "Handle server PROCESS EVENT. Cleans up the entry for that model."
  (when (string-match-p "killed\\|exited" event)
    (let ((model (process-get process 'llama-cpp-model)))
      (unless (string-match-p "finished" event)
        (message "llama-server for %s exited: %s" model (string-trim event)))
      (when model
        (setq llama-cpp--servers (assq-delete-all model llama-cpp--servers))))))

(defun llama-cpp--check-health (port)
  "Check health endpoint on PORT. Return t if healthy, nil otherwise."
  (condition-case nil
      (with-current-buffer
          (url-retrieve-synchronously
           (format "http://localhost:%d/health" port)
           'silent nil 3)
        (goto-char (point-min))
        (when (re-search-forward "^HTTP/1\\.1 200" nil t)
          t))
    (error nil)))

(defun llama-cpp--update-gptel-backend (port model)
  "Register a gptel backend for MODEL pointing at llama-server on PORT.
The backend name is `(llama-cpp-gptel-backend-name MODEL)'. Does not
mutate global `gptel-backend' / `gptel-model'; set them buffer-locally
per chat (see `llama-cpp-gptel-backend')."
  (when (featurep 'gptel)
    (gptel-make-openai (llama-cpp-gptel-backend-name model)
      :stream t
      :protocol "http"
      :host (format "localhost:%d" port)
      :key "no-key"
      :models (list model))))


;; ── Server List UI ──────────────────────────────────────────────────────

(defvar llama-cpp-list-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "k") #'llama-cpp-list-stop)
    (define-key map (kbd "R") #'llama-cpp-list-restart)
    (define-key map (kbd "RET") #'llama-cpp-list-show-log)
    map)
  "Keymap for `llama-cpp-list-mode'.")

(define-derived-mode llama-cpp-list-mode tabulated-list-mode "llama-cpp"
  "Major mode for managing running llama-server instances.
\\{llama-cpp-list-mode-map}"
  (setq tabulated-list-format
        [("Model" 36 t)
         ("Port" 6 t)
         ("PID" 8 t)
         ("Health" 10 t)
         ("Buffer" 32 nil)])
  (setq tabulated-list-padding 2)
  (add-hook 'tabulated-list-revert-hook #'llama-cpp--list-refresh nil t)
  (tabulated-list-init-header))

(defun llama-cpp--list-entries ()
  "Build `tabulated-list-entries' rows for every running server."
  (mapcar
   (lambda (model)
     (let* ((entry (llama-cpp--server-entry model))
            (proc (plist-get entry :process))
            (port (plist-get entry :port))
            (buffer-name (plist-get entry :buffer-name))
            (health (if (llama-cpp--check-health port) "ok" "starting")))
       (list model
             (vector (symbol-name model)
                     (number-to-string port)
                     (number-to-string (process-id proc))
                     health
                     (or buffer-name "")))))
   (llama-cpp--running-models)))

(defun llama-cpp--list-refresh ()
  "Repopulate the *llama-cpp-servers* buffer in place."
  (setq tabulated-list-entries (llama-cpp--list-entries))
  (tabulated-list-print t))

;;;###autoload
(defun llama-cpp-list-servers ()
  "Show a buffer listing every running llama-server.
In the buffer: \\<llama-cpp-list-mode-map>\\[llama-cpp-list-stop] stop, \
\\[llama-cpp-list-restart] restart, \\[llama-cpp-list-show-log] show log, \
\\<tabulated-list-mode-map>\\[revert-buffer] refresh, \\[quit-window] quit."
  (interactive)
  (let ((buf (get-buffer-create "*llama-cpp-servers*")))
    (with-current-buffer buf
      (llama-cpp-list-mode)
      (llama-cpp--list-refresh))
    (pop-to-buffer buf)))

(defun llama-cpp-list-stop ()
  "Stop the llama-server on the current line."
  (interactive)
  (let ((model (tabulated-list-get-id)))
    (unless model (user-error "No server on this line"))
    (when (yes-or-no-p (format "Stop llama-server for %s? " model))
      (llama-cpp-stop-server model)
      (llama-cpp--list-refresh))))

(defun llama-cpp-list-restart ()
  "Restart the llama-server on the current line."
  (interactive)
  (let ((model (tabulated-list-get-id)))
    (unless model (user-error "No server on this line"))
    (llama-cpp-restart-server model)
    (llama-cpp--list-refresh)))

(defun llama-cpp-list-show-log ()
  "Pop to the stdout buffer of the llama-server on the current line."
  (interactive)
  (let* ((model (tabulated-list-get-id))
         (entry (and model (llama-cpp--server-entry model)))
         (buffer-name (plist-get entry :buffer-name)))
    (cond
     ((not model) (user-error "No server on this line"))
     ((not (and buffer-name (get-buffer buffer-name)))
      (user-error "No buffer for %s" model))
     (t (pop-to-buffer buffer-name)))))


;; ── Cleanup ──────────────────────────────────────────────────────────────

(add-hook 'kill-emacs-hook
          (lambda ()
            (dolist (model (llama-cpp--running-models))
              (ignore-errors (llama-cpp-stop-server model)))))

(provide 'llama-cpp)
;;; llama-cpp.el ends here
