$commands_all = @()

$interpreter = "cmd"

Import-Csv "PATH_TO_CSV_WTH_CMD_DATA/$($interpreter)_commands.csv" |`
    ForEach-Object {
        $commands_all += @{
            "command_interpret_path"= $_.interpreter_argv_part;
            "command"=$_."command";
        }
    }

$obfuscation_techniques=@{
    "powershell"=@(@{
            "name"="token_obfuscation";
            "command"="token,all,1";
            "sample_number"=2000;
        },
        @{
            "name"="command_compressinng";
            "command"="compress,1";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_ASCII";
            "command"="encoding,1";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_hex";
            "command"="encoding,2";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_octal";
            "command"="encoding,3";
            "sample_number"=1000;
        },@{
           "name"="command_encoding_binary";
            "command"="encoding,4";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_SecureString";
            "command"="encoding,5";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_BXOR";
            "command"="encoding,6";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_special_chars";
            "command"="encoding,7";
            "sample_number"=1000;
        },@{
            "name"="command_encoding_whitespace";
            "command"="encoding,8";
            "sample_number"=1000;
        },@{
            "name"="command_string_concatenate";
            "command"="string,1";
            "sample_number"=2000;
        },@{
            "name"="command_string_concatenate_reorder";
            "command"="string,2";
            "sample_number"=2000;
        } );
    "cmd"=@(@{
            "name"="environment_variable_obfuscation_light";
            "command"="encoding,1";
            "sample_number"=5000;
        },
            @{
            "name"="environment_variable_obfuscation_medium";
            "command"="encoding,2";
            "sample_number"=5000;
        },
            @{
            "name"="payload_concat_ligth";
            "command"="payload,concat,1";
            "sample_number"=5000;
        },
            @{
            "name"="payload_concat_medium";
            "command"="payload,concat,2";
            "sample_number"=5000;
        },
            @{
            "name"="payload_concat_reverse_ligth";
            "command"="payload,reverse,1";
            "sample_number"=5000;
        },
            @{
            "name"="payload_concat_reverse_medium";
            "command"="payload,reverse,2";
            "sample_number"=5000;
        },
            @{
            "name"="payload_forcode";
            "command"="payload,forcode,1";
            "sample_number"=5000;
        }
    );
}

Import-Module PATH_TO_INVOKE_OBFUSCATION_PACKAGE\Invoke-Obfuscation.psd1
Import-Module PATH_TO_INVOKE_DOOSFUSCATION_PACKAGE\Invoke-DOSfuscation.psd1


$obfucated_commands = @()
foreach ($obfuscation_technique in $obfuscation_techniques[$interpreter])
{
    # randomly sample commands from the array
    $commands_all = $commands_all | Sort-Object {Get-Random}
    $commands = $commands_all[1..$obfuscation_technique["sample_number"]]

     Write-Host "Obfuscation technique: $($obfuscation_technique["name"]), number_of_samples: $($commands.count), current obfuscated_command_len: $($obfucated_commands.count)"

    $cnt = 0
    foreach ( $command in $commands )
    {
        Write-Progress -Activity 'Processing commands' -PercentComplete (($cnt / $commands.count) * 100)
        if($interpreter -eq "cmd") {
           $obfuscated_command =  Invoke-DOSfuscation -Command $command["command"] -CliCommand "$( $obfuscation_technique["command"] )" -Quiet;
        }else {
            $obfuscated_command = iex "Invoke-Obfuscation -ScriptBlock {$($command['command'])} -Command '$($obfuscation_technique['command'])' -Quiet"
        }

         $obfucated_commands += [PSCustomObject]@{
             Command_interpreter_path = $command["command_interpret_path"];
             Command = $command["command"];
             Obfuscated_command = $obfuscated_command;
             Technique = "$( $obfuscation_technique["name"] )";
         }
        $cnt ++
    }
}

#Export array to CSV
Write-Host "Final length before export $($obfucated_commands.count)"
$obfucated_commands | Export-Csv -Path "PATH_TO_EXPORT_OBFUSCATED_COMMANDS/$($interpreter)_commands_obfuscated.csv" -NoTypeInformation