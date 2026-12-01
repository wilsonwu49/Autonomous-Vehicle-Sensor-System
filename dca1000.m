classdef dca1000 < matlab.System & matlab.mixin.CustomDisplay
    %   Run "doc dca1000" for more information.

    %   Copyright 2024-2026 The MathWorks, Inc.
    properties(SetAccess = protected)
        % Name of the TI mmWave Radar sensor board. Supported options are
        % IWR6843ISK, AWR6843ISK, IWR6843AOPEVM, AWR6843AOPEVM, IWR1642BOOST,
        % AWR1642BOOST, AWR1843BOOST, IWR1843BOOST, AWR1843AOPEVM, and IWR1843AOPEVM.
        BoardName
        %  Serial port used for configuring the mmWave radar sensor
        ConfigPort
    end

    properties(SetAccess = protected)
        % Static IP on your PC where IQ data packets are received.
        % The value is Read-Only and is fixed "192.168.33.30".
        HostIPAddress = "192.168.33.30";
        % Chirp start frequency, in GHz, specified as a
        % positive real scalar
        StartFrequency
        % Chirp stop frequency, in GHz, specified as a
        % positive real scalar
        StopFrequency
        % Chirp stop frequency, in GHz, specified as a
        % positive real scalar
        CenterFrequency
        % Difference between the upper and lower cut-off
        % frequencies of radar receiver in GHz
        Bandwidth
        % Up chirp duration in micro seconds
        RampTime
        % Total duration of single chirp in micro seconds
        ChirpCycleTime
        % Slope of chirp as it ramps frequency in MHz/us
        SweepSlope
        % Number of ADC samples in a chirp
        SamplesPerChirp
        % ADC sampling frequency in kS/s
        ADCSampleRate
        % Number of chirps received in a frame
        NumChirps
        % Number of active receiver antennas
        NumReceivers
        % Active receiver antennas as a logical array
        ActiveReceivers
        % Number of active transmitter antennas
        NumTransmitters
        % Active transmitter antennas as a logical array
        ActiveTransmitters
        % Total time from start of one frame to start of
        % next frame in milli seconds. The IQ data will be generated in
        % intervals of this value
        FramePeriodicity
        % Range resolution (m)
        RangeResolution
        % Range rate resolution (m/s)
        RangeRateResolution
        % Azimuthal resolution (deg)
        AzimuthResolution
        % Elevation resolution (deg)
        ElevationResolution
        % Maximum range rate of the radar (m/s)
        MaximumRange
        % Maximum range of the radar (m)
        MaximumRangeRate
        % Num of unique subframes, for legacy this should be 1
        NumSubframes = 1
    end

    properties(Nontunable)
        %  Ethernet Packet delay in us from 5us to 500us
        %  to achieve different throughputs. Lower delay allows for higher
        %  bandwidth while increasing the probability of UDP packet drops at
        %  the PC end. When increasing Ethernet packet delay, streaming
        %  throughput is decreased due to slower data capturing.
        UDPPacketDelay = 50
        % File name with full path to the configuration file that stores commands
        % to configure the TI Radar
        ConfigFile
    end

    properties(Access = protected)
        % Method for windowing received samples. Possible options are
        % None (default) | Hanning | Hamming | Chebyshev | Rectangular
        RangeWindow = "None"
    end

    % Properties related to Recording
    properties
        % Valid file location on the PC where the
        % recordings will be stored. The default location is your current
        % directory.
        RecordLocation
        % Prefix to the file name of the files generated after the
        % recording
        RecordFilePrefix
        % Specifies the capture duration in seconds.
        % To record till you stops, specify RecordDuration as inf. In this
        % case to stop recording, call stopRecording function of the object.
        RecordDuration = 10
        % Record data file maximum size in MB. The default 1024
        MaxFileSize = 1024
    end

    properties(Hidden)
        SeqNumRecv
        ZeroFilledSeqNum
        UDPBufferSize = 67108864; % Buffer size of UDP Receive size
        NumSeqNumRecv = 0 % Variable to store the number of seq num received in order
        NumZeroFilledSeqNum = 0; % Variable to store the number of seq num not received
        NumOutOutOfOrderSeqNum = 0; % Variable to store the seqNum received out of order
    end

    properties(Access=protected,Nontunable)
        ParsedCfgStrings
    end

    properties(Access= protected)
        BoardObj
    end

    properties(Dependent, Nontunable, SetAccess = private)
        ProcessingChain
    end

    % Internal variables
    properties (Access = protected)
        SignalSpeed = 299792458 % speed of light in m/s
        UDPObjConfigPort
        UDPObjDataPort
        UDPObjDataPortBufferSize
        DCA1000IPAddress = "192.168.33.180";
        DCA1000ConfigPort = 4096
        DCA1000DataPort = 4098
        MaximumDatagramSize = 1500
        ConfigPortHandle
        ConfigPortBaudRate = 115200;
        Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
        DCACommandResponseUtility
        Timeout = 10
        DatagramSize = 1456;
        FrameSize
        FrameSizeInBytes
        FrameSizeInDatagram
        CliPath = '';
        DataFromPrevStep
        RawDataBuf
        SeqNumBuf
        NumBytesPerSample;
        BufferSizeMultiplicationFactor = 5
        PrevSeqNum = 0;
        DCAConfigFile
        ErrorMsg = {};
        WarnMsgs = {};
        RecordingStatusTimer = [];
        RecordingStatusTimerListener = [];
        StatusTimerInterval = 7.5;
        StopMsgPrinted = false;
        MetaDataSuffix = "RecordingParameters"
        Window
        RecordingInProgress = -4029
        MaxUpdateRateTested = 30;
        CurrentIdx % Current subframe index that is extracted
    end

    methods
        function set.BoardName(obj,value)
            try
                supportedBoards = matlabshared.timmwaveradar.boardClasses.DCA1000BoardUtilities.getDCA1000SupportedBoards();
                % check if specified board is available in the list of all
                % supported boards
                obj.BoardName = string(validatestring(value,supportedBoards,mfilename,'BoardName',1));
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.BoardObj(obj,value)
            boardwithTIPrefix = strcat("TI ",value);
            obj.BoardObj =  matlabshared.timmwaveradar.boardClasses.BoardClassStaticMethods.getBoardObj(boardwithTIPrefix);
        end

        function processingChain = get.ProcessingChain(obj)
            processingChain = obj.BoardObj.getProcessingChain;
        end

        function set.ProcessingChain(~,~)
            error(message('timmwaveradar:errors:ProcessingChainReadOnly'));
        end

        function set.ConfigFile(obj,value)
            try
                validateattributes(value,{'string','char'},{'nonempty'},mfilename,message('timmwaveradar:messages:ConfigFile').getString);
                [~,~,ext] = fileparts(value);
                % Check if correct extension is provided for config file
                if isempty(char(ext))
                    error(message('timmwaveradar:errors:ExtensionMissing'));
                end
                % Check if the specified file exists
                if ~exist(value,'file')
                    error(message('timmwaveradar:errors:UnableTofindConfigFile',value));
                end
                configFile = value;
                % get the full path
                if ~isempty(which(value))
                    configFile = which(value);
                end
                % Parse the config file and get the values of properties based
                % on config file The config commands that is required for
                % configuring radar will be send from here
                [~,errMsg] = obj.BoardObj.determineProcessingChain(configFile);
                if ~isempty(errMsg)
                    error(errMsg);
                end
                parseConfigFile(obj,configFile);
                obj.ConfigFile = configFile;
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.RangeWindow(obj,value)
            try
                supportedWindowingMethods = ["None", "Hamming", "Chebyshev", "Hann"];
                obj.RangeWindow = validatestring(value,supportedWindowingMethods,mfilename,'RangeWindow',1);
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.UDPPacketDelay(obj,value)
            try
                validateattributes(value,{'numeric'},{'integer','nonempty','real','nonnan','scalar','finite','>=',5,'<=',500},mfilename,'UDPPacketDelay');
                obj.UDPPacketDelay = double(value);
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.RecordLocation(obj,value)
            try
                if ischar(value)
                    attributes = {'nonempty'};
                else
                    attributes = {'nonempty','scalar'};
                end
                validateattributes(value,{'char','string'},attributes,mfilename,'RecordLocation');
                [~,fold,~] = fileparts(value);
                invalidChars = {'@','$',' %',' &' '\', '/' ':' '*' '?'};
                if contains(fold,invalidChars)
                    invalidChars = '@, $, %, &, \, /, :, *, ?';
                    error(message('timmwaveradar:errors:invalidRecordLocation',invalidChars));
                end
                obj.RecordLocation = string(value);
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.RecordFilePrefix(obj,value)
            try
                % less than 90 characters letters, numbers, spaces, and ( ) _ -
                if ischar(value)
                    attributes = {'nonempty'};
                else
                    attributes = {'nonempty','scalar'};
                end
                validateattributes(value,{'char','string'},attributes,mfilename,'RecordFilePrefix');
                invalidChars = {'@','$',' %',' &' '\', '/' ':' '*' '?'};
                maximumNumChar = 50;
                if contains(value,invalidChars) || numel(char(value)) > maximumNumChar
                    invalidChars = '@, $, %, &, \, /, :, *, ?';
                    error(message('timmwaveradar:errors:InvalidFilePrefix',invalidChars,maximumNumChar));
                end
                obj.RecordFilePrefix = string(value);
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.RecordDuration(obj,value)
            try
                if ~isinf(value)
                    minValue = 40e-3;
                    maxValue = double(0xFFFFFFFF) * 1e-3;
                    validateattributes(value,{'numeric'},{'nonempty','nonnan','scalar','real','finite','>=',minValue,'<=',maxValue},mfilename,'RecordDuration');
                    obj.RecordDuration = double(value);
                else
                    validateattributes(value,{'numeric'},{'nonempty','nonnan','scalar'},mfilename,'RecordDuration');
                    obj.RecordDuration = inf;
                end
            catch ME
                throwAsCaller(ME);
            end
        end

        function set.MaxFileSize(obj,value)
            try
                minValue = 1;
                maxValue =1024;
                validateattributes(value,{'numeric'},{'integer','nonempty','nonnan','scalar','finite','>=',minValue,'<=',maxValue},mfilename,'MaxFileSize');
                obj.MaxFileSize = double(value);
            catch ME
                throwAsCaller(ME);
            end
        end

        function obj = dca1000(varargin)
            if isdeployed()
                % register error message catalog in MATLAB compiler
                % workflow. Sometimes resource catalogs are not
                % automatically detected in application compiler workflow,
                %  hence force set the location
                m = message('timmwaveradar:messages:sensorStart');
                try
                    m.getString();
                catch
                    vendorMFilePath = fileparts(matlabshared.timmwaveradar.getTIMMWaveRadarRoot);
                    matlab.internal.msgcat.setAdditionalResourceLocation(vendorMFilePath);
                end
            end

            try
                if nargin<1
                    supportedBoards = matlabshared.timmwaveradar.boardClasses.DCA1000BoardUtilities.getDCA1000SupportedBoards();
                    errorString = strjoin(supportedBoards,', ');
                    error(message('timmwaveradar:errors:DCAIncorrectFirstArgument',errorString));
                end
                obj.BoardName = varargin{1};
                obj.BoardObj = obj.BoardName;
                p = inputParser;
                p.PartialMatching = true;
                addRequired(p,'BoardName');
                addParameter(p, 'ConfigFile', '');
                addParameter(p, 'ConfigPort','');
                addParameter(p, 'UDPPacketDelay', 25);
                addParameter(p, 'RecordLocation', fullfile(pwd,'dca1000Data'));
                addParameter(p, 'RecordFilePrefix','iqData');
                addParameter(p, 'RecordDuration', 10);
                addParameter(p, 'MaxFileSize', 1024);
                %Parsing common N-V pairs
                parse(p, varargin{:});
                userProvidedConfigFile = ~ismember('ConfigFile',p.UsingDefaults);
                if ~userProvidedConfigFile
                    obj.ConfigFile = obj.BoardObj.getDefaultConfigFileDCA1000Internal();
                elseif matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validateLegacyBoard(obj.BoardName)
                    obj.ConfigFile = p.Results.ConfigFile;
                else
                    obj.BoardObj.setDetectedProcessingChain(p.Results.ConfigFile);
                    obj.ConfigFile = p.Results.ConfigFile;
                end

                % If user has specified config port validate the value and
                % set the value else try to find the COM port based on
                % enumeration
                if ismember('ConfigPort',p.UsingDefaults)
                    lookForConfigPort = true;
                else
                    lookForConfigPort = false;
                end
                % Set the ConfigPort property after validation
                setConfigPort(obj,p.Results.ConfigPort,lookForConfigPort)

                obj.UDPPacketDelay = p.Results.UDPPacketDelay;
                obj.RecordLocation = p.Results.RecordLocation;
                obj.RecordFilePrefix = p.Results.RecordFilePrefix;
                obj.RecordDuration = p.Results.RecordDuration;
                obj.MaxFileSize = p.Results.MaxFileSize;

                % Validate the TI Radar by sending version command and
                % queryDemoStatus and see the response from the board
                [obj.ConfigPortHandle, ~,~,sensorState,~,errorMsg,warnMsgs] = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.testRadarConnection...
                    (obj.ConfigPort,obj.BoardObj);
                if ~isempty(errorMsg)
                    error(errorMsg);
                end
                if ~isempty(warnMsgs)
                    for i = 1:numel(warnMsgs)
                        matlabshared.timmwaveradar.localizedWarning(warnMsgs{i});
                    end
                end

                if ~strcmpi(sensorState,obj.BoardObj.getProcessingChain)
                    if userProvidedConfigFile
                        % User's config file doesn't match device firmware
                        configChain = obj.BoardObj.getProcessingChain();
                        error(message('timmwaveradar:errors:ProcessingChainMismatchConstructor', configChain, sensorState));
                    else
                        % Default config was used - update board to match
                        % device firmware and reload correct default
                        obj.BoardObj.setProcessingChain(sensorState);
                        obj.ConfigFile = obj.BoardObj.getDefaultConfigFileDCA1000Internal();
                    end
                end               

                % Create the Utility to construct config commands to send to
                % DCA1000;
                obj.DCACommandResponseUtility = matlabshared.timmwaveradar.DCACommandResponseUtility;
                % Test the DCA1000 connection by checking the FPGA version
                [obj.UDPObjConfigPort,obj.UDPObjDataPort,errorMsg,warnMsgs] = obj.DCACommandResponseUtility.testDCA1000Connection(obj.HostIPAddress,obj.DCA1000IPAddress, ...
                    obj.DCA1000ConfigPort, obj.DCA1000DataPort);
                if ~isempty(errorMsg)
                    error(errorMsg);
                end
                if ~isempty(warnMsgs)
                    for i = 1:numel(warnMsgs)
                        matlabshared.timmwaveradar.localizedWarning(warnMsgs{i});
                    end
                end

                % Delete the UDP objects here. If the user uses setup(),
                % the UDP object will be created or if the user uses
                % startRecording, then CLI tools will create it
                obj.UDPObjDataPort.destruct();
                obj.UDPObjConfigPort.destruct();

                % Stop the sensor before configuring
                obj.BoardObj.CfgCommandsUtilitySDKObject.sendSensorStop(obj.ConfigPortHandle);
                obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
            catch ME
                throwAsCaller(ME)
            end            
        end

        function updateProcessingChain(obj)
            try
                if matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validateLegacyBoard(obj.BoardName)
                    error(message('timmwaveradar:errors:UnsupportedProcessingChainChange'));
                else
                    if isRecording(obj) 
                        error(message('timmwaveradar:errors:ChangeProcessingChainWhileRecording'));                        
                    end
                    if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Streaming
                        error(message('timmwaveradar:errors:ChangePrcoessingChainWhileStreaming'));
                    end
                    obj.releaseImpl();
                    cfgPort = obj.ConfigPortHandle.Port;                
                    if  ~isempty(obj.ConfigPortHandle) && isvalid(obj.ConfigPortHandle)
                        delete(obj.ConfigPortHandle);
                    end   
                    boardName = strcat("TI ",obj.BoardName);
                    workflow = matlab.hwmgr.internal.hwsetup.register.TIMMWaveDCAProcessingChainWorkflow(boardName,obj.BoardObj,cfgPort);
                    % Store pre-workflow chain so DownloadAppimage can skip
                    % flashing if device already runs the same chain
                    workflow.ProcessingChainStored = obj.BoardObj.getProcessingChain();
                    workflow.launch;
                    workflow.Window.bringToFront();
                    waitfor(workflow);
                    [obj.ConfigPortHandle, ~,~,sensorState,~,errorMsg,warnMsgs] = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.testRadarConnection...
                        (obj.ConfigPort,obj.BoardObj);
                    if ~isempty(errorMsg)
                        obj.BoardObj.clearHwSetupConfigFile();
                        error(errorMsg);
                    end
                    if ~isempty(warnMsgs)
                        for i = 1:numel(warnMsgs)
                            matlabshared.timmwaveradar.localizedWarning(warnMsgs{i});
                        end
                    end

                    % Validate device's actual chain matches selected chain.
                    % If workflow was interrupted, warn and align with device.
                    selectedChain = obj.BoardObj.getProcessingChain();
                    if ~isempty(sensorState) && ischar(sensorState) && ~strcmpi(sensorState, selectedChain)
                        matlabshared.timmwaveradar.localizedWarning('timmwaveradar:errors:ProcessingChainDeviceMismatch', selectedChain, sensorState);
                        obj.BoardObj.setProcessingChain(sensorState);
                        obj.BoardObj.clearHwSetupConfigFile();
                    end

                    % Cache and clear the hwsetup config file before use to
                    % ensure cleanup regardless of whether set.ConfigFile succeeds
                    hwSetupCfg = obj.BoardObj.HwSetupConfigFile;
                    obj.BoardObj.clearHwSetupConfigFile();
                    if ~isempty(hwSetupCfg) && isfile(hwSetupCfg)
                        obj.ConfigFile = hwSetupCfg;
                    else
                    obj.ConfigFile = obj.BoardObj.getDefaultConfigFileDCA1000Internal();
                    end
                   
                end 
                
            catch ME
                throwAsCaller(ME)
            end             
        end

        function startRecording(obj)
            %     startRecording(dcaObj), start Recording of the IQ data to a file
            %     in host PC. The recording will continue till the RecordDuration
            %     specified or by calling stopRecording function, whichever happens
            %     first. The location at which recording is available is defined
            %     by the property RecordLocation of the dca1000 and the name
            %     name of recorded files will have a prefix specified by property
            %     "RecordFilePrefix". The following files will be generated after
            %      the recording:
            %       - Binary files containing raw ADC data (IQ data) read from TI
            %       radar. The function will appends "_Raw_n" to the prefix
            %       specified. After the file size exceed the "MaxFileSize" value
            %       specified, the data will be captured into another file. Each
            %       subsequent file will have a "_Raw_n" appended to the given file
            %       prefix where n is a number starting from 0.
            %       - MAT file containing a structure that stores information about
            %      Radar configurations and recording parameters.
            %      - Copy of the config file with extension .cfg used for
            %      configuring the radar
            %      - CSV file containing information about the data capture
            %     Note: To read the data from the binary files use the object
            %     dca1000FileReader
            try
                folderCreated = false;
                if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Streaming
                    error(message('timmwaveradar:errors:RecordingWhileStreaming'))
                end
                % get the path where mmWaveStudio is installed from
                % preference
                obj.CliPath = getCLIPath(obj);
                % obj.CliPath = "C:\ti\mmwave_studio_03_01_04_04\mmWaveStudio\PostProc";
                % Create structure to store parameters for the json file
                % Validate object location
                folderCreated = validateRecordLocation(obj);
                dcaCfgStruct.SaveFileLocation = obj.RecordLocation;
                % Validate savefile prefix
                dcaCfgStruct.SaveFilePrefix = obj.RecordFilePrefix;
                % Input record duration has to be in milliseconds
                dcaCfgStruct.RecordDuration = obj.RecordDuration * 1e3;
                dcaCfgStruct.MaxFileSize = obj.MaxFileSize;
                dcaCfgStruct.PacketDelay = obj.UDPPacketDelay;
                % Get the json file to configure the DCA1000
                obj.DCAConfigFile = matlabshared.timmwaveradar.getDCACfgJson(dcaCfgStruct);

                % the CLI tools only work in the path where they are
                % installed. Ensure to do a pushd before executing CLI
                % commands
                pushdCliPathCmd = string(strcat("pushd ", char(obj.CliPath)));
                % Configure FPGA
                cliCmd = obj.DCACommandResponseUtility.getRecordingConfigCmd('fpga',obj.DCAConfigFile);
                [status, log] = system(pushdCliPathCmd + cmdsep + cliCmd);
                if status ~= 0
                    if status == -5
                        error(message('timmwaveradar:errors:UDPConnectFailed'));
                    else
                        error(message('timmwaveradar:errors:CLIFailure',num2str(status),log));
                    end
                end
                %Configure record delay
                cliCmd = obj.DCACommandResponseUtility.getRecordingConfigCmd('record',obj.DCAConfigFile);
                [status, log] = system(pushdCliPathCmd + cmdsep + cliCmd);
                if status ~= 0
                    error(message('timmwaveradar:errors:CLIFailure',num2str(status),log));
                end
                % Display the warning message in command line letting the
                % user know about the start of recording and to not to
                % close the window
                matlabshared.timmwaveradar.localizedWarning(message('timmwaveradar:messages:StartRecordingMsg',string(datetime("now"))));
                % Start recording
                try
                    cliCmd = obj.DCACommandResponseUtility.getRecordingConfigCmd('start_record',obj.DCAConfigFile);
                    [status, log] = system(pushdCliPathCmd + cmdsep + cliCmd);
                    if status ~= 0
                        error(message('timmwaveradar:errors:CLIFailure',num2str(status),log));
                    end
                    % Send configuration commands to configure TI Radar
                    sendConfigData(obj.BoardObj.CfgCommandsUtilitySDKObject,obj.ConfigPortHandle, obj.ParsedCfgStrings);
                catch ME
                    disp(message('timmwaveradar:messages:RecordingStopped',string(datetime('now')),obj.RecordLocation).getString);
                    obj.StopMsgPrinted = true;
                    throwAsCaller(ME);
                end
                obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.Recording;
                % The RecordingStatusTimer will check the recording status at
                % frequent periods. If recording is not happening, it will
                % let the user know the
                if obj.RecordDuration < obj.StatusTimerInterval
                    obj.StatusTimerInterval = obj.RecordDuration+0.5;
                end
                obj.RecordingStatusTimer = internal.IntervalTimer(obj.StatusTimerInterval);
                obj.RecordingStatusTimerListener = event.listener(obj.RecordingStatusTimer,'Executing',@(source,data) obj.checkRecordingProgress);
                obj.RecordingStatusTimer.start();
                % Store the config file and other meta info in the folder
                % specified
                storeMetaData(obj);
                obj.StopMsgPrinted = false;
                % Set the StreamingMode as Recording
            catch ME
                if ~strcmpi(ME.identifier,'timmwaveradar:errors:RecordingWhileStreaming')
                    obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
                end
                [obj.RecordingStatusTimer,obj.RecordingStatusTimerListener] = clearTimers(obj,obj.RecordingStatusTimer);
                if folderCreated
                    [~, ~, ~] = rmdir(obj.RecordLocation, 's');
                end
                throwAsCaller(ME);
            end
        end

        function stopRecording(obj)
            %STOPRECORDING(dcaObj), stop the IQ data recording. User can use
            %     RecordDuration property of the dca1000 object to specify how long
            %     they want to record. If the user calls the stopRecording before
            %     the specified duration, the recording will stop. To bypass
            %     "RecordDuration" completely, i.e to record till user calls
            %     stopRecording function, specify the "RecordDuration" as inf.
            try
                if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Recording
                    % Stop the sensor
                    [obj.RecordingStatusTimer,obj.RecordingStatusTimerListener] = clearTimers(obj,obj.RecordingStatusTimer);
                    % If the stop message is already not printed, print the
                    % stop message. Stop message can be printed by
                    % RecordingStatusTimerListener
                    if ~obj.StopMsgPrinted
                        disp(message('timmwaveradar:messages:RecordingStopped',string(datetime('now')),obj.RecordLocation).getString);
                        obj.StopMsgPrinted = true;
                    end
                    obj.BoardObj.CfgCommandsUtilitySDKObject.sendSensorStop(obj);
                    if isRecording(obj)
                        % stop recording
                        pushdCliPathCmd = string(strcat("pushd ", char(obj.CliPath)));
                        cliCmd = obj.DCACommandResponseUtility.getRecordingConfigCmd('stop_record',obj.DCAConfigFile);
                        [status, log] = system(pushdCliPathCmd + cmdsep + cliCmd);
                        if status ~= 0
                            error(message('timmwaveradar:errors:CLIFailure',num2str(status),log));
                        end
                    end
                    obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
                end
            catch ME
                throwAsCaller(ME);
            end
        end

        function isRecording=  isRecording(obj)
            %     isRecording(dcaObj), can be used to check the status of
            %     recording. isRecording returns true if Recording is ongoing and
            %     false if no recording is ongoing
            isRecording = false;
            try
                % stop recording
                if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Recording
                    pushdCliPathCmd = string(strcat("pushd ", char(obj.CliPath)));
                    cliCmd = obj.DCACommandResponseUtility.getRecordingConfigCmd('query_status',obj.DCAConfigFile);
                    [status, ~] = system(pushdCliPathCmd + cmdsep + cliCmd);
                    if status == obj.RecordingInProgress
                        isRecording = true;
                    end
                end
            catch ME
                throwAsCaller(ME);
            end
        end

        function methods(~)
            % Function to display all the functions available for dca100
            % class
            fprintf('\n');
            fprintf('   step\n');
            fprintf('   release\n');
            fprintf('   startRecording\n');
            fprintf('   isRecording\n');
            fprintf('   stopRecording\n');
            fprintf('\n');
        end
    end


    methods (Access = protected)
        function setupImpl(obj)
            try
                if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Recording
                    error(message('timmwaveradar:errors:StreamingWhileRecording'))
                end
                % Initialize the buffers and variables
                obj.FrameSizeInBytes = zeros(1, obj.NumSubframes);
                obj.FrameSize        = zeros(1, obj.NumSubframes);
                obj.NumBytesPerSample = obj.BoardObj.getNumBytesPerSample;
                for i = 1:obj.NumSubframes
                    obj.FrameSizeInBytes(i) = obj.NumChirps(i) * obj.NumReceivers(i) * obj.SamplesPerChirp(i) * obj.NumBytesPerSample;
                    obj.FrameSize(i) = obj.FrameSizeInBytes(i) / 2; % each sample is 2 bytes
                end
                obj.FrameSizeInDatagram = ceil(sum(obj.FrameSizeInBytes)/obj.DatagramSize);
                bufferSize = obj.BufferSizeMultiplicationFactor * obj.FrameSizeInDatagram;
                % Buffer to store, the data from UDP, seqnumber, and the
                % missing sequence number
                obj.RawDataBuf = matlabshared.timmwaveradar.HelperBuffer(bufferSize);
                obj.SeqNumBuf = matlabshared.timmwaveradar.HelperBuffer(bufferSize);
                obj.ZeroFilledSeqNum = matlabshared.timmwaveradar.HelperBuffer(bufferSize*500);
                obj.SeqNumRecv = matlabshared.timmwaveradar.HelperBuffer(bufferSize*500);
                % This is the buffer to store the unprocessed data from the
                % previous step. Assume the frame ending is at mth index of
                % the nth datagram. m+1:size(datagram) will be the start of
                % next frame This buffer is for storing the
                % m+1:size(datagram) points
                obj.DataFromPrevStep = matlabshared.timmwaveradar.HelperBuffer(sum(obj.FrameSizeInBytes));

                % Construct the connection to config port to configure radar
                obj.UDPObjConfigPort = matlabshared.timmwaveradar.DCAConnectionObj.getDCAConnectionObj('RemoteIPAddress',obj.DCA1000IPAddress,'LocalIPAddress',obj.HostIPAddress,'LocalIPPort', ...
                    obj.DCA1000ConfigPort,'RemoteIPPort',obj.DCA1000ConfigPort,'DatagramPacketSize',obj.MaximumDatagramSize);
                obj.UDPObjConfigPort.ThrowError = true;

                %  Construct the connection to dataport to receive data
                obj.UDPObjDataPort = matlabshared.timmwaveradar.DCAConnectionObj.getDCAConnectionObj('RemoteIPAddress',obj.DCA1000IPAddress,'LocalIPAddress',obj.HostIPAddress,'LocalIPPort', ...
                    obj.DCA1000DataPort,'RemoteIPPort',obj.DCA1000DataPort,'DatagramPacketSize',obj.MaximumDatagramSize, "UDPBufferSize", obj.UDPBufferSize);
                obj.UDPObjDataPort.ThrowError = true;

                % Configure FPGA
                dataStruct.LVDSMode = obj.BoardObj.getNumLVDSLane;
                obj.DCACommandResponseUtility.ThrowError = true;
                packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_CONFIG_FPGA,dataStruct);
                obj.UDPObjConfigPort.write(packet);
                status = checkResponseFromDCA(obj.DCACommandResponseUtility,obj.UDPObjConfigPort,matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_CONFIG_FPGA);
                % status = 1, success
                if status ~= 0
                    error(message('timmwaveradar:errors:NoResponseDCA1000'));
                end

                % Configure packet delay and size (constant)
                dataStruct.RecordDelay = obj.UDPPacketDelay;
                packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_CONFIG_RECORD,dataStruct);
                obj.UDPObjConfigPort.write(packet);
                status = checkResponseFromDCA( obj.DCACommandResponseUtility,obj.UDPObjConfigPort,matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_CONFIG_RECORD);
                % status = 1, success
                if status ~= 0
                    error(message('timmwaveradar:errors:NoResponseDCA1000'));
                end

                % Check the system aliveness
                packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_SYSTEM_ALIVENESS);
                obj.UDPObjConfigPort.write(packet);
                status = checkResponseFromDCA(obj.DCACommandResponseUtility,obj.UDPObjConfigPort,matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_SYSTEM_ALIVENESS);
                % status = 1, success
                if status ~= 0
                    error(message('timmwaveradar:errors:NoResponseDCA1000'));
                end

                % Start record
                packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_START_RECORD);
                obj.UDPObjConfigPort.write(packet);
                status = checkResponseFromDCA( obj.DCACommandResponseUtility,obj.UDPObjConfigPort,matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_START_RECORD);
                % status = 1, success
                if status ~= 0
                    error(message('timmwaveradar:errors:NoResponseDCA1000'));
                end

                % Send the config data to the TI Radar
                sendConfigData(obj.BoardObj.CfgCommandsUtilitySDKObject,obj.ConfigPortHandle, obj.ParsedCfgStrings);
                obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.Streaming;
                obj.PrevSeqNum = 0;
                obj.NumSeqNumRecv = 0;
                obj.NumZeroFilledSeqNum = 0;
                obj.NumOutOutOfOrderSeqNum = 0;
                obj.CurrentIdx = 0;
            catch ME
                if ~strcmpi(ME.identifier,'timmwaveradar:errors:StreamingWhileRecording')
                    obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
                end
                if isa(obj.UDPObjConfigPort,'matlabshared.timmwaveradar.DCAConnectionObj')
                    obj.UDPObjConfigPort.destruct();
                end
                if isa(obj.UDPObjDataPort,'matlabshared.timmwaveradar.DCAConnectionObj')
                    obj.UDPObjDataPort.destruct();
                end
                throwAsCaller(ME);
            end
        end

        function [iqData, frameNum] = stepImpl(obj)
            %    iqData = step(dcaObj) reads one sample of IQ data from TI mmWave
            %    Radar using the DCA1000 capture card
            %
            % The outputs are:
            %   iqData - IQ data corresponding to a frame/iqData cube (group of chirps in a
            %   period specified by FramePeriodicity) in complex double. The value
            %   is returned as array of size SamplesPerChirp by NumReceiverAntennas
            %   by NumChirps where SamplesPerChirp, NumReceiverAntennas and
            %   NumChirps are properties of the class dca1000 and is derived from
            %   the ConfigFile specified.
            %
            %   System objects may be called directly like a function instead of
            %   using the step method. For example, y = step(obj) and y = obj() are
            %   equivalent.
            try
                % If there is only frame, then currentIdx will always be 1
                % else it will keep on updating on each
                if obj.NumSubframes == 1
                    obj.CurrentIdx = 1;
                else
                    obj.CurrentIdx = obj.CurrentIdx + 1;
                    if obj.CurrentIdx > obj.NumSubframes
                        obj.CurrentIdx = 1;
                    end
                end
                frameNum = obj.CurrentIdx;
                % find the total number of bytes available in all the ML
                % buffers
                numBytesAvailable = double(obj.DataFromPrevStep.NumUnreadSamples) + (double(obj.RawDataBuf.NumUnreadSamples) * obj.DatagramSize);
                % Find the number of datagrams to read from the raw data buffer
                numReqDatagrams = ceil((obj.FrameSizeInBytes(obj.CurrentIdx) - numBytesAvailable)/obj.DatagramSize);
                % numDatagramsRead = 0;
                ts = tic;
                while numReqDatagrams > 0 && toc(ts) < obj.Timeout
                    datagram = obj.UDPObjDataPort.read();
                    % numDatagramsRead = numDatagramsRead +
                    % numDatagramsToRead;
                    if ~isempty(datagram)
                        % for i = 1:numel(rawDatagrams)
                        % Get the sequence number of the datagram
                        seqNum = typecast(uint8(datagram(1:4)),'uint32');
                        % Ideally seqnum should be obj.PrevSeqNum + 1
                        if seqNum == obj.PrevSeqNum +1
                            data = uint8(datagram(11:end));
                            inputSize = numel(data);
                            if inputSize ~= obj.DatagramSize
                                data = [data;zeros(obj.DatagramSize-inputSize,1,'uint8')];
                            end
                            write(obj.RawDataBuf,data');
                            write(obj.SeqNumBuf,seqNum);
                            obj.PrevSeqNum = seqNum;
                            numReqDatagrams = numReqDatagrams-1;
                            % This is for debugging
                            write(obj.SeqNumRecv,seqNum);
                            obj.NumSeqNumRecv = obj.NumSeqNumRecv+1;
                        elseif seqNum <= obj.PrevSeqNum
                            % This case is for out of sequence packet
                            % find the location of the seqnum
                            firstSeqNum = peek(obj.SeqNumBuf,1);
                            if seqNum < firstSeqNum
                                % not useful anymore the packet was
                                % already processed, hence discard the
                                % packet
                            elseif seqNum >= firstSeqNum
                                % Write the packet to specific index
                                idx = firstSeqNum-seqNum;
                                indexWrite(obj.RawDataBuf,data,idx);
                                indexWrite(obj.SeqNumBuf,seqNum,idx);
                                numReqDatagrams = numReqDatagrams-1;
                            end
                            obj.NumOutOutOfOrderSeqNum = obj.NumOutOutOfOrderSeqNum+1;
                            % In this case do not update PrevSeqNum
                        elseif seqNum > obj.PrevSeqNum
                            % Fill zeros in places of missing packets
                            % If u receive 6 and the previous one was
                            % 4, then zero fill for 1 packet (6-4-1)
                            numPacketsToZeroFill = seqNum - obj.PrevSeqNum-1;
                            if numPacketsToZeroFill>= obj.RawDataBuf.Capacity - obj.RawDataBuf.NumUnreadSamples
                                error(message('timmwaveradar:errors:DCABuffersOverflow'));
                            end
                            % For the missing sequence numbers fill
                            % zeros
                            write(obj.RawDataBuf,zeros(numPacketsToZeroFill,obj.DatagramSize,'uint8'));
                            write(obj.SeqNumBuf,(obj.PrevSeqNum+1:seqNum-1)');
                            % Store the data received
                            data = uint8(datagram(11:end));
                            inputSize = numel(data);
                            if inputSize ~= obj.DatagramSize
                                data = [data;zeros(obj.DatagramSize-inputSize,1,'uint8')];
                            end
                            write(obj.RawDataBuf,data');
                            write(obj.SeqNumBuf,seqNum);
                            obj.ZeroFilledSeqNum.write((obj.PrevSeqNum+1:seqNum-1)');
                            obj.PrevSeqNum = seqNum;
                            numReqDatagrams = numReqDatagrams-(numPacketsToZeroFill+1);
                            obj.NumZeroFilledSeqNum = obj.NumZeroFilledSeqNum + 1;
                        end
                    end
                end

                numBytesAvailable = double(obj.DataFromPrevStep.NumUnreadSamples) + (double(obj.RawDataBuf.NumUnreadSamples) * obj.DatagramSize);
                if numBytesAvailable < obj.FrameSizeInBytes(obj.CurrentIdx)
                    asyncStatusFcn(obj);
                    if ~isempty(obj.ErrorMsg)
                        msg = obj.ErrorMsg{1};
                        obj.ErrorMsg = {};
                        error(msg);
                    end
                    if ~isempty(obj.WarnMsgs)
                        for i = 1:numel(obj.WarnMsgs)
                            matlabshared.timmwaveradar.localizedWarning(obj.WarnMsgs{i});
                        end
                    end
                    error(message('timmwaveradar:errors:NoDataRecievedDCA1000'));
                end
                data = [obj.DataFromPrevStep.read(obj.DataFromPrevStep.NumUnreadSamples)',reshape(obj.RawDataBuf.read(obj.RawDataBuf.NumUnreadSamples)',1,[])];
                if numel(data)>obj.FrameSizeInBytes(obj.CurrentIdx)
                    obj.DataFromPrevStep.write(data(obj.FrameSizeInBytes(obj.CurrentIdx)+1:end)');
                end
                read(obj.SeqNumBuf,obj.SeqNumBuf.NumUnreadSamples);
                iqData = obj.BoardObj.parseIQDataStreaming(obj.BoardObj,data(1:obj.FrameSizeInBytes(obj.CurrentIdx)),obj.SamplesPerChirp(obj.CurrentIdx),obj.NumChirps(obj.CurrentIdx),obj.NumReceivers(obj.CurrentIdx),obj.NumBytesPerSample);               
                
            catch ME
                throwAsCaller(ME)
            end
        end


        function releaseImpl(obj)
            %     release(dcaObj), stop IQ data streaming and allow changes to
            %     System object Non-tunable properties. The function release will
            %     not stop streaming if the IQ data is getting recorded using
            %     functions related to recording ie startRecording().
            try
                if obj.Mode == matlabshared.timmwaveradar.enums.StreamingMode.Streaming
                    % Stop the sensor
                    obj.BoardObj.CfgCommandsUtilitySDKObject.sendSensorStop(obj);
                    % Stop DCA1000 Radar
                    obj.UDPObjConfigPort.ThrowError = true;
                    obj.UDPObjDataPort.ThrowError = true;
                    obj.DCACommandResponseUtility.ThrowError = true;
                    packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_STOP_RECORD);
                    obj.UDPObjConfigPort.write(packet);
                    status = checkResponseFromDCA(obj.DCACommandResponseUtility,obj.UDPObjConfigPort, matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_STOP_RECORD);
                    % status = 1, success
                    if status ~= 0
                        error(message('timmwaveradar:errors:NoResponseDCA1000'));
                    end
                    obj.UDPObjConfigPort.destruct();
                    obj.UDPObjDataPort.destruct();
                    obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
                end
            catch ME
                throwAsCaller(ME);
            end
        end

        function obj = cloneImpl(~)%#ok
            try
                error(message('timmwaveradar:errors:UnsupportedFunctionDCA1000',message('timmwaveradar:messages:Clone').getString));
            catch ME
                throwAsCaller(ME);
            end
        end

        function displayScalarObject(obj)
            % Function for  custom object display
            header = getHeader(obj);
            disp(header);
            obj.showProperties;
            name = inputname(1);
            out  = ['Show <a href="matlab:showAllProperties(' name ')" style="font-weight:bold">all properties</a>',' <a href="matlab:showFunctions(' name ')" style="font-weight:bold">all functions</a>'];
            if ~isempty(out)
                disp(out);
            end
            fprintf('\n');
            % Allow for the possibility of a footer.
            footer = getFooter(obj);
            if ~isempty(footer)
                disp(footer);
            end
        end

        function cliPath = getCLIPath(obj)
            prefGroupName = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.getPrefGroupName();
            prefPathName = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.getPathPrefName();
            if ispref(prefGroupName,prefPathName)
                mmWaveStudioFieldName =  matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.getmmWaveStudioFieldName(obj.BoardName);
                prefValue = getpref(prefGroupName,prefPathName);
                if isfield(prefValue,mmWaveStudioFieldName) && ~isempty(prefValue.(mmWaveStudioFieldName))
                    mmWaveStudioPath = prefValue.(mmWaveStudioFieldName);
                    [valid,cliPath] = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validatemmWaveStudioCLITools(mmWaveStudioPath);
                    if ~valid || isempty(cliPath)
                        error(message('timmwaveradar:errors:UnableToFindMMWaveStudio'));
                    end
                else
                    error(message('timmwaveradar:errors:UnableToFindMMWaveStudio'));
                end
            else
                error(message('timmwaveradar:errors:UnableToFindMMWaveStudio'));
            end
        end
        
        function parseConfigFile(obj,value)
            % extract the config commands
            obj.ParsedCfgStrings = obj.BoardObj.CfgCommandsUtilitySDKObject.extractConfigCommand(value);
            % Validate and parse config information
            isIQDataStreaming = true;
            [cfgDataStruct,parsedCfgCommands,obj.ParsedCfgStrings] = obj.BoardObj.CfgCommandsUtilitySDKObject.parseCfg(obj.BoardObj,obj.ParsedCfgStrings,isIQDataStreaming);
            % After getting all the commands, validate the corelation
            % between commands
            obj.BoardObj.CfgCommandsUtilitySDKObject.advancedParseCfg(obj.BoardObj,cfgDataStruct,parsedCfgCommands);
            % calculates the properties values based on config file
            parameters = obj.BoardObj.CfgCommandsUtilitySDKObject.getRadarParams(obj.BoardObj,cfgDataStruct,obj.SignalSpeed);
            % Basic chirp and Radar parameters
            obj.StartFrequency = parameters.StartFrequency/1e9;
            obj.StopFrequency = parameters.StopFrequency/1e9;
            obj.CenterFrequency = parameters.CenterFrequency/1e9;
            obj.Bandwidth = parameters.Bandwidth/1e9;
            obj.FramePeriodicity = parameters.FramePeriod * 1e3; % The parser converts everything in SI units, use ms
            if parameters.FramePeriod < 1/obj.MaxUpdateRateTested
                matlabshared.timmwaveradar.localizedWarning(message('timmwaveradar:errors:HighFrameRate'));
            end
            obj.RampTime = parameters.RampEndTime;
            obj.ChirpCycleTime = parameters.ChirpCycleTime;
            obj.SweepSlope = parameters.FreqSlopeConst / 1e12;
            obj.SamplesPerChirp = parameters.NumADCSamples;
            obj.ADCSampleRate = parameters.DigitalOSR/1e3;
            obj.NumChirps = parameters.NumChirps;
            obj.NumReceivers = parameters.NumRxAnt;
            obj.NumSubframes = numel(obj.SamplesPerChirp);
            obj.ActiveReceivers =  matlabshared.timmwaveradar.HelperInt2bin(uint8(parameters.ActiveReceivers),4);
            obj.NumTransmitters =  parameters.NumTxAnt;
            obj.ActiveTransmitters = matlabshared.timmwaveradar.HelperInt2bin(uint8(parameters.ActiveTransmitters),obj.BoardObj.MaxNumTransmitters);
            % Parameters calculated based on config file
            obj.RangeResolution = parameters.RangeResolution;
            obj.RangeRateResolution = parameters.RangeRateResolution;
            obj.AzimuthResolution = parameters.AzimuthResolution;
            obj.ElevationResolution = parameters.ElevationResolution;
            obj.MaximumRange = parameters.MaximumRange;
            obj.MaximumRangeRate = parameters.MaximumRangeRate;
        end

        function setConfigPort(obj,port,lookForConfigPort)
            detectedConfigPorts = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.getPossibleConfigPorts();
            if lookForConfigPort
                % Get the COM ports that has expected display names of the
                % config port and data port for the TI boards
                if numel(detectedConfigPorts)>1
                    error(message('timmwaveradar:errors:MultipleCOMPortsAutoDetection',"ConfigPort"));
                    % If no config ports are detected with the specified
                    % display name, then error out
                elseif isempty(char(detectedConfigPorts))
                    error(message('timmwaveradar:errors:UnableToDetectPortDCA1000',"ConfigPort"));
                else
                    obj.ConfigPort = detectedConfigPorts;
                end
            else
                obj.ConfigPort = matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validateSerialPorts(port,"ConfigPort",detectedConfigPorts,false);
            end
        end

        function asyncStatusFcn(obj)
            try
                % Check if a async status message is received from the
                % DCA1000
                obj.DCACommandResponseUtility.ThrowError = false;
                obj.UDPObjConfigPort.ThrowError = false;
                [data, ~,errorMsg,warnMsg] = checkResponseFromDCA(obj.DCACommandResponseUtility,obj.UDPObjConfigPort, matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_SYSTEM_ASYNC_STATUS);
                obj.DCACommandResponseUtility.ThrowError = true;
                obj.UDPObjConfigPort.ThrowError = true;
                if ~isempty(errorMsg)
                    obj.ErrorMsg{end+1} = errorMsg;
                    return;
                end
                if ~ isempty(warnMsg)
                    obj.WarnMsg{end+1} = warnMsg;
                end
            catch ME
                obj.ErrorMsg{end+1} = ME.message;
                return;
            end
            try
                data = uint16(data);
                if bitget(data,1) == 1
                    obj.ErrorMsg{end+1} = message('timmwaveradar:errors:NoLVDSdata');
                elseif bitget(data,3) == 1
                    obj.ErrorMsg{end+1} = message('timmwaveradar:errors:EEPROMFailure');
                elseif bitget(data,8) == 1
                    obj.WarnMsg{end+1} = message('timmwaveradar:errors:DDRFull');
                elseif bitget(data,10) == 1
                    obj.WarnMsg{end+1} = message('timmwaveradar:errors:LVDSBufferFull');
                end
            catch ME
                obj.ErrorMsg{end+1} = ME.message;
                return;
            end
        end

        function checkRecordingProgress(obj,~)
            isRecord = isRecording(obj);
            if ~isRecord
                try
                    % If the user closes the command window that opens
                    % up during startRecording. isRecording will return
                    % zero, however DCA1000 will be sending data. To
                    % stop this send a stop command via UDP Port
                    obj.BoardObj.CfgCommandsUtilitySDKObject.sendSensorStop(obj);
                    obj.UDPObjConfigPort = matlabshared.timmwaveradar.DCAConnectionObj.getDCAConnectionObj('RemoteIPAddress',obj.DCA1000IPAddress,'LocalIPAddress',obj.HostIPAddress,'LocalIPPort', ...
                        obj.DCA1000ConfigPort,'RemoteIPPort',obj.DCA1000ConfigPort,'DatagramPacketSize',obj.MaximumDatagramSize);
                    obj.UDPObjConfigPort.ThrowError = false;
                    packet = obj.DCACommandResponseUtility.getDCACommandPacket(matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_STOP_RECORD);
                    obj.UDPObjConfigPort.write(packet);
                    checkResponseFromDCA(obj.DCACommandResponseUtility,obj.UDPObjConfigPort, matlabshared.timmwaveradar.enums.DCACommandCodes.CMD_CODE_STOP_RECORD);
                    clearUDPObjectCreated(obj,obj.UDPObjConfigPort);
                catch ME
                end
                if ~obj.StopMsgPrinted
                    disp(message('timmwaveradar:messages:RecordingStopped',string(datetime('now')),obj.RecordLocation).getString);
                    obj.StopMsgPrinted = true;
                end
                obj.RecordingStatusTimer.stop();
                obj.Mode = matlabshared.timmwaveradar.enums.StreamingMode.None;
            end
        end

        function [timr,listener] = clearTimers(~,timr)
            if ismethod(timr,'isRunning') && timr.isRunning
                timr.stop();
            end
            timr = [];
            listener = [];
        end

        function udpObj = clearUDPObjectCreated(~,udpObj)
            if ismethod(udpObj,'destruct')
                udpObj.destruct();
            end
            udpObj = [];
        end

        function storeMetaData(obj)
            % get all properties as structure and save it in the Record
            % location
            RecordingParameters = struct;
            props = properties(obj);
            for i= 1 : numel(props)
                RecordingParameters.(props{i}) = obj.(props{i});
            end
            if ~matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validateLegacyBoard(obj.BoardName)
                    RecordingParameters.ProcessingChain = obj.ProcessingChain;
            end
            loc = fullfile(obj.RecordLocation,strcat(obj.RecordFilePrefix,'_',obj.MetaDataSuffix,'.mat'));
            save(loc,obj.MetaDataSuffix);
            % Copy the config parameters to the RecordLocation
            try
                loc = fullfile(obj.RecordLocation,strcat(obj.RecordFilePrefix,'_ConfigFile.cfg'));
                fid = fopen(loc,'w');
                for i = 1:numel(obj.ParsedCfgStrings)
                    fprintf(fid,'%s\n',obj.ParsedCfgStrings(i));
                end
                fclose(fid);
            catch ME
                fclose(fid);
                throwAsCaller(ME);
            end
        end

        function win = getWindow(obj)
            switch(obj.RangeWindow)
                case 'Hann'
                    win = hanning(obj.SamplesPerChirp);
                case 'Hamming'
                    win = hamming(obj.SamplesPerChirp);
                case 'Chebyshev'
                    win = chebwin(obj.SamplesPerChirp);
                case 'None'
                    win = rectwin(obj.SamplesPerChirp);
                otherwise
                    win = rectwin(obj.SamplesPerChirp);
            end
            win = win./sum(win); % scale window
            win = win*ones(1,obj.NumReceivers);
        end

        function folderCreated = validateRecordLocation(obj)
            folderCreated = false;
            % Check if the folder exist
            if ~isfolder(obj.RecordLocation)
                % Try creating the folder
                [~,msg] = mkdir(obj.RecordLocation);
                if ~isempty(msg)
                    msg = strrep(msg,'  ','');
                    msg = strrep(msg,char(13),'');
                    msg = strrep(msg,newline,'');
                    error(message('timmwaveradar:errors:UnableToCreateFile',obj.RecordLocation,msg));
                else
                    folderCreated = true;
                end
            end
            % Try opening a file with write access in the location
            % specified
            [fid,msg] = fopen(fullfile(obj.RecordLocation,'dca1000WritePermissionChk.txt'),'w');
            if ~isempty(msg) && fid == -1
                msg = strrep(msg,'  ','');
                msg = strrep(msg,char(13),'');
                msg = strrep(msg,newline,'');
                error(message('timmwaveradar:errors:UnableToCreateFile',obj.RecordLocation,msg));
            else
                fclose(fid);
                delete(fullfile(obj.RecordLocation,'dca1000WritePermissionChk.txt'));
            end
        end
    end

    methods(Hidden, Access = public)
        function showProperties(obj)
            fprintf('              BoardName: "%s"\n', obj.BoardName);
            fprintf('             ConfigPort: "%s"\n', obj.ConfigPort);
            fprintf('          HostIPAddress: "%s"\n', obj.HostIPAddress);
            fprintf('         UDPPacketDelay: %d (us)\n', obj.UDPPacketDelay);
            fprintf('             ConfigFile: "%s"\n', obj.ConfigFile);
            if ~matlabshared.timmwaveradar.TImmWaveRadarUtilitiesShared.validateLegacyBoard(obj.BoardName)
                fprintf('        ProcessingChain: %s\n', obj.ProcessingChain);
            end
            fprintf('           NumSubframes: %d\n\n', obj.NumSubframes);
            


            fprintf('Recording Properties\n');
            fprintf('       RecordLocation: "%s"\n', obj.RecordLocation);
            fprintf('     RecordFilePrefix: "%s"\n', obj.RecordFilePrefix);
            fprintf('       RecordDuration: %d (s)\n', obj.RecordDuration);
            fprintf('          MaxFileSize: %d (MB)\n', obj.MaxFileSize);

            fprintf('\n');
        end

        function showAllProperties(obj)
            obj.showProperties
            fprintf('All Properties\n');
            fieldwidth = 22;
            matlabshared.timmwaveradar.printProperty('StartFrequency', obj.StartFrequency,fieldwidth,'(GHz)');
            matlabshared.timmwaveradar.printProperty('StopFrequency', obj.StopFrequency,fieldwidth,'(GHz)');
            matlabshared.timmwaveradar.printProperty('CenterFrequency', obj.CenterFrequency,fieldwidth,'(GHz)');
            matlabshared.timmwaveradar.printProperty('Bandwidth', obj.Bandwidth,fieldwidth,'(GHz)');
            matlabshared.timmwaveradar.printProperty('RampTime', obj.RampTime,fieldwidth,'(us)');
            matlabshared.timmwaveradar.printProperty('ChirpCycleTime', obj.ChirpCycleTime,fieldwidth,'(us)');
            matlabshared.timmwaveradar.printProperty('SweepSlope', obj.SweepSlope,fieldwidth, '(MHz/us)');
            matlabshared.timmwaveradar.printProperty('SamplesPerChirp', obj.SamplesPerChirp,fieldwidth);
            matlabshared.timmwaveradar.printProperty('ADCSampleRate', obj.ADCSampleRate,fieldwidth,'(ksps)');
            matlabshared.timmwaveradar.printProperty('NumChirps', obj.NumChirps,fieldwidth);
            matlabshared.timmwaveradar.printProperty('NumReceivers', obj.NumReceivers,fieldwidth);
            matlabshared.timmwaveradar.printProperty('ActiveReceivers', obj.ActiveReceivers,fieldwidth);
            matlabshared.timmwaveradar.printProperty('NumTransmitters', obj.NumTransmitters,fieldwidth);
            matlabshared.timmwaveradar.printProperty('ActiveTransmitters',obj.ActiveTransmitters,fieldwidth);
            matlabshared.timmwaveradar.printProperty('FramePeriodicity', obj.FramePeriodicity,fieldwidth,'(ms)');
            fprintf('\n');
            matlabshared.timmwaveradar.printProperty('RangeResolution', obj.RangeResolution,fieldwidth,'(m)');
            matlabshared.timmwaveradar.printProperty('RangeRateResolution', obj.RangeRateResolution,fieldwidth,'(m/s)');
            matlabshared.timmwaveradar.printProperty('AzimuthResolution', obj.AzimuthResolution,fieldwidth,'(degrees)');
            matlabshared.timmwaveradar.printProperty('ElevationResolution', obj.ElevationResolution,fieldwidth,'(degrees)');
            matlabshared.timmwaveradar.printProperty('MaximumRange', obj.MaximumRange,fieldwidth,'(m)');
            matlabshared.timmwaveradar.printProperty('MaximumRangeRate', obj.MaximumRangeRate,fieldwidth,'(m/s)');

            fprintf('\n');
        end



        function showFunctions(~)
            % Function to display all the functions available for dca100
            % class
            fprintf('\n');
            fprintf('   step\n');
            fprintf('   release\n');
            fprintf('   startRecording\n');
            fprintf('   isRecording\n');
            fprintf('   stopRecording\n');
            fprintf('\n');
        end

        function delete(obj)
            if ~isempty(obj) && isvalid(obj)
                obj.UDPObjDataPort = clearUDPObjectCreated(obj,obj.UDPObjDataPort);
                obj.UDPObjConfigPort = clearUDPObjectCreated(obj,obj.UDPObjConfigPort);
                [obj.RecordingStatusTimer,obj.RecordingStatusTimerListener] = clearTimers(obj,obj.RecordingStatusTimer);
                delete(obj.ConfigPortHandle);
            end
        end
    end
end
