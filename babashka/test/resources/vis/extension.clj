(ns vis.extension
  "Host services for trusted Babashka extension tools."
  (:refer-clojure :exclude [read-line])
  (:import [java.util Base64]))

(def ^:dynamic ^:no-doc *host-call* nil)

(defn- call!
  [op payload]
  (if *host-call*
    (*host-call* op payload)
    (throw (ex-info "Use Vis extension services inside a tool call." {}))))

(defn setting "Read a setting declared by this extension." [id] (call! :setting (name id)))

(defn getenv "Read an environment variable declared by this extension." [name] (call! :env name))

(defn state-dir
  "Return the absolute path to this extension's state directory."
  []
  (call! :state-dir nil))

(defn attach-file!
  "Attach a file to this tool call. Give an absolute path."
  ([path] (attach-file! path {}))
  ([path opts] (call! :attach (assoc opts :path (str path)))))

(defn attach-bytes!
  "Attach bytes to this tool call. Give :filename or :media-type in opts."
  [^bytes data opts]
  (call! :attach (assoc opts :base64 (.encodeToString (Base64/getEncoder) data))))

(defn caller
  "Return the session ID, turn number, and whether the caller is a child session."
  []
  (let [row (call! :caller nil)]
    {:session-id (get row "session_id") :turn (get row "turn") :is-child (get row "is_child")}))

(defn workspace-root
  "Return the absolute workspace path for the calling session."
  []
  (call! :workspace-root nil))

(defn temp-dir "Return a writable scratch directory for this tool call." [] (call! :temp-dir nil))

(defn ask!
  "Ask the person for text. Set :is-masked for a secret."
  [opts]
  (let [row (call! :ask opts)]
    {:status (keyword (get row "status")) :value (get row "value")}))

(defn- unsupported!
  [operation]
  (throw (ex-info (str operation " is not supported by the session jail service.")
                  {:type :vis/unsupported})))

(defn run-process!
  "Run a jailed process with separate output streams. Not supported yet."
  ([_argv] (unsupported! "run-process!"))
  ([_argv _opts] (unsupported! "run-process!")))

(defn spawn-process!
  "Start a persistent jailed process with line I/O. Not supported yet."
  ([_argv] (unsupported! "spawn-process!"))
  ([_argv _opts] (unsupported! "spawn-process!")))

(defn write-stdin!
  "Write text to an owned process. Not supported yet."
  [_handle _text]
  (unsupported! "write-stdin!"))

(defn read-line
  "Read a process output line. Not supported yet."
  [_handle _timeout-ms]
  (unsupported! "read-line"))

(defn alive? "Check an owned process. Not supported yet." [_handle] (unsupported! "alive?"))

(defn kill! "Stop an owned process. Not supported yet." [_handle] (unsupported! "kill!"))

(defn notify!
  "Send a session notice. Options include :level, :title, and :duration-ms."
  ([text] (notify! text {}))
  ([text opts] (call! :notify (assoc opts :text text))))
